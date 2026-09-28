uint32 SCHEMA_VERSION=1

std_msgs/Header header
uint32 schema_version
string capture_id
uint64 sequence
uint64 capture_monotonic_ns
string calibration_id
geometry_msgs/Pose pose_enu
int32 odometry_quality
CompressedStream[] streams
