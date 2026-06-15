#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
订阅 IMU 与 /scout_status 轮速，融合发布 nav_msgs/Odometry 与 odom -> base_link TF。

融合策略（use_wheel_fusion=true 且轮速有效时）：
  - 姿态 yaw：IMU 四元数或 z 轴角速度积分
  - 位置：轮速线速度 + IMU yaw 积分（避免 IMU 加速度漂移）
  - twist：轮速线/角速度（角速度可与 IMU 陀螺仪互补融合）

轮速超时或未启用时回退为纯 IMU 积分。

服务：
  ~reset (std_srvs/Empty)  重置位姿与速度
"""

from __future__ import print_function

import math
import threading

import rospy
import tf2_ros
from geometry_msgs.msg import Quaternion, TransformStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu
from std_srvs.srv import Empty, EmptyResponse

try:
    from scout_msgs.msg import ScoutStatus
except ImportError:
    ScoutStatus = None


GRAVITY = 9.80665


def normalize_yaw(yaw):
    while yaw > math.pi:
        yaw -= 2.0 * math.pi
    while yaw < -math.pi:
        yaw += 2.0 * math.pi
    return yaw


def yaw_from_quaternion(q):
    siny = 2.0 * (q.w * q.z + q.x * q.y)
    cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny, cosy)


def quaternion_from_yaw(yaw):
    q = Quaternion()
    q.x = 0.0
    q.y = 0.0
    q.z = math.sin(yaw * 0.5)
    q.w = math.cos(yaw * 0.5)
    return q


def rotate_vector_by_quaternion(vx, vy, vz, q):
    """Rotate body-frame vector to world frame using orientation quaternion."""
    qx, qy, qz, qw = q.x, q.y, q.z, q.w

    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)

    wx = vx + qw * tx + (qy * tz - qz * ty)
    wy = vy + qw * ty + (qz * tx - qx * tz)
    wz = vz + qw * tz + (qx * ty - qy * tx)
    return wx, wy, wz


def has_valid_orientation(msg):
    if msg.orientation_covariance[0] < 0.0:
        return False
    norm = math.sqrt(
        msg.orientation.w ** 2
        + msg.orientation.x ** 2
        + msg.orientation.y ** 2
        + msg.orientation.z ** 2
    )
    return norm > 1e-6


class ImuOdomNode(object):
    def __init__(self):
        rospy.init_node("imu_odom", anonymous=False)

        self.imu_topic = rospy.get_param("~imu_topic", "/imu/data")
        self.odom_topic = rospy.get_param("~odom_topic", "/odom")
        self.odom_frame = rospy.get_param("~odom_frame", "odom")
        self.base_frame = rospy.get_param("~base_frame", "base_footprint")
        self.use_imu_orientation = bool(rospy.get_param("~use_imu_orientation", True))
        self.use_2d = bool(rospy.get_param("~use_2d", True))
        self.integrate_position = bool(rospy.get_param("~integrate_position", True))
        self.velocity_decay = float(rospy.get_param("~velocity_decay", 0.02))
        self.gravity = float(rospy.get_param("~gravity", GRAVITY))
        self.publish_tf = bool(rospy.get_param("~publish_tf", True))
        self.max_dt = float(rospy.get_param("~max_dt", 0.5))

        self.use_wheel_fusion = bool(rospy.get_param("~use_wheel_fusion", True))
        self.scout_status_topic = rospy.get_param("~scout_status_topic", "/scout_status")
        self.wheel_timeout = float(rospy.get_param("~wheel_timeout", 0.3))
        self.wheel_linear_scale = float(rospy.get_param("~wheel_linear_scale", 1.0))
        self.wheel_angular_scale = float(rospy.get_param("~wheel_angular_scale", 1.0))
        self.yaw_rate_fusion_alpha = float(
            rospy.get_param("~yaw_rate_fusion_alpha", 0.8))
        self.fallback_imu_position = bool(
            rospy.get_param("~fallback_imu_position", False))

        self._x = 0.0
        self._y = 0.0
        self._z = 0.0
        self._vx = 0.0
        self._vy = 0.0
        self._vz = 0.0
        self._yaw = 0.0
        self._orientation = Quaternion(w=1.0, x=0.0, y=0.0, z=0.0)
        self._last_imu_time = None
        self._last_imu_gyro_z = 0.0
        self._using_wheel = False

        self._wheel_lock = threading.Lock()
        self._wheel_linear_v = 0.0
        self._wheel_angular_v = 0.0
        self._wheel_stamp = None

        self._odom_pub = rospy.Publisher(self.odom_topic, Odometry, queue_size=10)
        self._tf_broadcaster = tf2_ros.TransformBroadcaster()

        rospy.Subscriber(self.imu_topic, Imu, self._imu_cb, queue_size=100)
        if self.use_wheel_fusion:
            if ScoutStatus is None:
                rospy.logwarn(
                    "use_wheel_fusion=true but scout_msgs not found; "
                    "falling back to IMU-only odometry.")
                self.use_wheel_fusion = False
            else:
                rospy.Subscriber(
                    self.scout_status_topic, ScoutStatus,
                    self._scout_status_cb, queue_size=50)
        rospy.Service("~reset", Empty, self._handle_reset)

        fusion_mode = "imu+wheel" if self.use_wheel_fusion else "imu-only"
        rospy.loginfo(
            "IMU odom ready | mode=%s imu=%s wheel=%s odom=%s tf=%s->%s",
            fusion_mode,
            self.imu_topic,
            self.scout_status_topic if self.use_wheel_fusion else "n/a",
            self.odom_topic,
            self.odom_frame,
            self.base_frame,
        )

    def _handle_reset(self, _req):
        self._x = 0.0
        self._y = 0.0
        self._z = 0.0
        self._vx = 0.0
        self._vy = 0.0
        self._vz = 0.0
        self._yaw = 0.0
        self._orientation = Quaternion(w=1.0, x=0.0, y=0.0, z=0.0)
        self._last_imu_time = None
        self._last_imu_gyro_z = 0.0
        self._using_wheel = False
        rospy.loginfo("IMU odom reset.")
        return EmptyResponse()

    def _scout_status_cb(self, msg):
        stamp = msg.header.stamp if msg.header.stamp else rospy.Time.now()
        with self._wheel_lock:
            self._wheel_linear_v = float(msg.linear_velocity) * self.wheel_linear_scale
            self._wheel_angular_v = float(msg.angular_velocity) * self.wheel_angular_scale
            self._wheel_stamp = stamp

    def _wheel_data_valid(self, now):
        if not self.use_wheel_fusion:
            return False
        with self._wheel_lock:
            stamp = self._wheel_stamp
            linear_v = self._wheel_linear_v
            angular_v = self._wheel_angular_v
        if stamp is None:
            return False
        age = (now - stamp).to_sec()
        if age < 0.0 or age > self.wheel_timeout:
            return False
        return True, linear_v, angular_v

    def _fused_yaw_rate(self, imu_gyro_z, wheel_angular_v):
        alpha = max(0.0, min(1.0, self.yaw_rate_fusion_alpha))
        return alpha * imu_gyro_z + (1.0 - alpha) * wheel_angular_v

    def _update_orientation(self, msg, dt):
        if self.use_imu_orientation and has_valid_orientation(msg):
            self._orientation = msg.orientation
            self._yaw = yaw_from_quaternion(msg.orientation)
            return

        self._yaw = normalize_yaw(self._yaw + msg.angular_velocity.z * dt)
        self._orientation = quaternion_from_yaw(self._yaw)

    def _integrate_from_wheel(self, dt, linear_v, angular_v):
        """Integrate position using wheel linear speed and IMU yaw."""
        vx_world = linear_v * math.cos(self._yaw)
        vy_world = linear_v * math.sin(self._yaw)

        self._vx = vx_world
        self._vy = vy_world
        self._vz = 0.0 if self.use_2d else self._vz

        self._x += vx_world * dt
        self._y += vy_world * dt

    def _integrate_motion_imu(self, msg, dt):
        """Integrate position from IMU linear acceleration (fallback)."""
        if not self.integrate_position:
            self._vx = 0.0
            self._vy = 0.0
            self._vz = 0.0
            return

        ax_b = msg.linear_acceleration.x
        ay_b = msg.linear_acceleration.y
        az_b = msg.linear_acceleration.z

        ax_w, ay_w, az_w = rotate_vector_by_quaternion(
            ax_b, ay_b, az_b, self._orientation
        )
        az_w -= self.gravity

        if self.use_2d:
            ax_w = ax_b * math.cos(self._yaw) - ay_b * math.sin(self._yaw)
            ay_w = ax_b * math.sin(self._yaw) + ay_b * math.cos(self._yaw)
            az_w = 0.0

        self._vx += ax_w * dt
        self._vy += ay_w * dt
        self._vz += az_w * dt

        if self.velocity_decay > 0.0:
            decay = max(0.0, 1.0 - self.velocity_decay)
            self._vx *= decay
            self._vy *= decay
            if not self.use_2d:
                self._vz *= decay

        self._x += self._vx * dt
        self._y += self._vy * dt
        if not self.use_2d:
            self._z += self._vz * dt

    def _integrate_motion(self, msg, dt, stamp):
        if not self.integrate_position:
            self._vx = 0.0
            self._vy = 0.0
            self._vz = 0.0
            self._using_wheel = False
            return

        wheel = self._wheel_data_valid(stamp)
        if wheel:
            _, linear_v, angular_v = wheel
            self._integrate_from_wheel(dt, linear_v, angular_v)
            self._using_wheel = True
            return

        self._using_wheel = False
        if self.fallback_imu_position:
            self._integrate_motion_imu(msg, dt)
        else:
            self._vx = 0.0
            self._vy = 0.0
            self._vz = 0.0

    def _publish_odom(self, stamp):
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = self.odom_frame
        odom.child_frame_id = self.base_frame

        odom.pose.pose.position.x = self._x
        odom.pose.pose.position.y = self._y
        odom.pose.pose.position.z = 0.0 if self.use_2d else self._z

        if self.use_2d:
            odom.pose.pose.orientation = quaternion_from_yaw(self._yaw)
        else:
            odom.pose.pose.orientation = self._orientation

        if self._using_wheel:
            wheel = self._wheel_data_valid(stamp)
            if wheel:
                _, linear_v, angular_v = wheel
                odom.twist.twist.linear.x = linear_v
                odom.twist.twist.linear.y = 0.0
                odom.twist.twist.linear.z = 0.0
                odom.twist.twist.angular.z = self._fused_yaw_rate(
                    self._last_imu_gyro_z, angular_v)
            else:
                odom.twist.twist.linear.x = 0.0
                odom.twist.twist.linear.y = 0.0
                odom.twist.twist.linear.z = 0.0
                odom.twist.twist.angular.z = self._last_imu_gyro_z
        else:
            odom.twist.twist.linear.x = self._vx
            odom.twist.twist.linear.y = self._vy
            odom.twist.twist.linear.z = 0.0 if self.use_2d else self._vz
            odom.twist.twist.angular.z = self._last_imu_gyro_z

        odom.pose.covariance[0] = 0.05 if self._using_wheel else 0.1
        odom.pose.covariance[7] = 0.05 if self._using_wheel else 0.1
        odom.pose.covariance[14] = 0.1
        odom.pose.covariance[35] = 0.02 if self._using_wheel else 0.05
        odom.twist.covariance[0] = 0.05 if self._using_wheel else 0.2
        odom.twist.covariance[7] = 0.2
        odom.twist.covariance[14] = 0.2
        odom.twist.covariance[35] = 0.02 if self._using_wheel else 0.1

        self._odom_pub.publish(odom)

        if self.publish_tf:
            tf_msg = TransformStamped()
            tf_msg.header.stamp = stamp
            tf_msg.header.frame_id = self.odom_frame
            tf_msg.child_frame_id = self.base_frame
            tf_msg.transform.translation.x = odom.pose.pose.position.x
            tf_msg.transform.translation.y = odom.pose.pose.position.y
            tf_msg.transform.translation.z = odom.pose.pose.position.z
            tf_msg.transform.rotation = odom.pose.pose.orientation
            self._tf_broadcaster.sendTransform(tf_msg)

    def _imu_cb(self, msg):
        stamp = msg.header.stamp if msg.header.stamp else rospy.Time.now()
        self._last_imu_gyro_z = float(msg.angular_velocity.z)

        if self._last_imu_time is None:
            self._last_imu_time = stamp
            if self.use_imu_orientation and has_valid_orientation(msg):
                self._orientation = msg.orientation
                self._yaw = yaw_from_quaternion(msg.orientation)
            return

        dt = (stamp - self._last_imu_time).to_sec()
        self._last_imu_time = stamp
        if dt <= 0.0 or dt > self.max_dt:
            return

        self._update_orientation(msg, dt)
        self._integrate_motion(msg, dt, stamp)
        self._publish_odom(stamp)


if __name__ == "__main__":
    try:
        ImuOdomNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
