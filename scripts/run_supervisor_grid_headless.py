import os
import subprocess
import sys

os.environ['SUPERVISOR_GRID_RVIZ'] = 'false'
# If run_supervisor_grid.py doesn't read SUPERVISOR_GRID_RVIZ yet,
# add 'rviz:=false' to its ros2 launch arg list once and commit it.
sys.exit(subprocess.call([sys.executable, 'scripts/run_supervisor_grid.py', *sys.argv[1:]]))
