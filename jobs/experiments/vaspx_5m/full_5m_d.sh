#!/bin/bash
#SBATCH -p genoaxq
#SBATCH -N 1
#SBATCH -n 128
#SBATCH --time 05:00:00
#SBATCH --propagate=NONE
#SBATCH -J vaspx5m-d
#SBATCH -o /home/hellanottar/aneurismFSI_vasp/logs/%x-%j.out
# Cycle 2 of the 5M run: the hi-pass of d again, on 64 ranks (128 hardware threads) of n021. On defq it read and
# filtered all steps, then hung while writing to D1, without an error, until the time limit: in full_5m_b.sh (32 ranks
# on n002, 23 GB written) and alone (64 ranks on n001, job 1587674, 482 of 1,903 steps, 25 GB). The other outputs of
# this size were written from n022 (xeonmaxq). Not exclusive: a long job of another user has 2 CPUs of n021.
source $SLURM_SUBMIT_DIR/env_5m.sh  # submitted from the tools folder of the commit
H=$P/hi_pass/displacement_25_to_1000.vtkhdf
rm -f $P/hi_pass/displacement_25_to_1000*
# The tool, with SIGUSR1 printing the Python stack to the log.
TOOL='import faulthandler, runpy, signal, sys; faulthandler.register(signal.SIGUSR1); runpy.run_module(sys.argv.pop(1), run_name="__main__", alter_sys=True)'

# Once the output exists, stop the ranks when it hasn't changed for 15 minutes, after printing each rank's state and
# kernel wait channel here and its Python stack in the tool's log.
( while sleep 60; do
    [ -f $H ] || continue
    age=$(( $(date +%s) - $(stat -c %Y $H) ))
    [ $age -lt 900 ] && continue
    pids=$(pgrep -u $USER -f "^[^ ]*python -c import faulthandler")
    [ -z "$pids" ] && continue
    echo "$(date +%T) watchdog: $H unchanged for $age s, stopping the ranks"
    for p in $pids; do echo "$p $(awk '/^State/{print $2, $3}' /proc/$p/status) $(cat /proc/$p/wchan 2>/dev/null)"; done
    kill -USR1 $pids; sleep 30; kill -KILL $pids
    break
done ) &
WATCHDOG=$!
disown
trap "kill $SAMPLER $WATCHDOG 2>/dev/null" EXIT

run hi_pass_d mpirun -n 64 python -c "$TOOL" ${FEM#python -m }.create_hi_pass_visualization $R -q d --bands 25 1000 --amplitude --window 100 \
    --points 0.0287731 0.0206753 0.0286068 --verbose
status=$?
ls -la $P/hi_pass
exit $status  # so that "afterok" jobs don't start on a partial file
