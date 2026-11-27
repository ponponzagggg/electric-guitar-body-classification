#!/bin/bash
cd /home/fyp-ik2604/aist4010_milestone_tmp
nohup bash remote_train.sh > train.log 2>&1 &
echo $! > train.pid
echo started $(cat train.pid)
