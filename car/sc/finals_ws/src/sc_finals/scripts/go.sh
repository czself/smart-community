#!/bin/bash
# 一键出发：给 finals_node 发出发信号
rostopic pub -1 /finals/start std_msgs/Empty "{}"
