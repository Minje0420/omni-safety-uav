uint32 SCHEMA_VERSION=1

std_msgs/Header header
uint32 schema_version
string capture_id
uint64 sequence
uint64 capture_monotonic_ns
uint64 remote_started_ns
uint64 remote_finished_ns
ThreatObservation[] threats

