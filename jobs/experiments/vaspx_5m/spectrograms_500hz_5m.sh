#!/bin/bash
#SBATCH -p genoaxq
#SBATCH -N 1
#SBATCH -n 8
#SBATCH --time 04:00:00
#SBATCH --propagate=NONE
#SBATCH -J vaspx5m-spec500
#SBATCH -o /home/hellanottar/aneurismFSI_vasp/logs/%x-%j.out
# Cycle 2 of the 5M run: the spectrograms of full_5m_a.sh and full_5m_b.sh again, at the same sample points and with the
# same colour ranges, shown up to 500 Hz (the tool's default is 800 Hz), as on the 800k twin.
source $SLURM_SUBMIT_DIR/env_5m.sh  # submitted from the tools folder of the commit
O=$P/spec_0-500Hz
mkdir -p $O
spec() {  # spec <q> <samples> [options]
    local q=$1 samples=$2; shift 2
    run spectrograms_500hz_$q python -c "from vasp.postprocessing.postprocessing_h5py.vtkhdf_spectra import main_spectrograms; main_spectrograms()" \
        $R --fsi-region 0.024 0.02 0.03 0.008 --num-windows-per-sec 6 -q $q --samples $P/spectral_samples_$samples.npz \
        --output $O --ylim 500 "$@"
}
spec v fluid --min-color -20 &
spec p fluid &
spec d solid --min-color -40 --max-color -22 &
spec wss wall --wss-input $P/wss.vtkhdf &
wait
ls $O/spectrograms
