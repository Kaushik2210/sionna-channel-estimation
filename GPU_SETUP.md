# GPU setup checklist (for Phase 3: pyAerial / cuPHY)

pyAerial runs NVIDIA's real Aerial GPU code from Python, inside NVIDIA's
container. It needs an NVIDIA GPU, which a typical laptop does not have.
Check the official pyAerial getting-started page first; versions and
requirements change, and the steps below are the shape of the process, not a
substitute for it.

## 1. Find a GPU

- [ ] Ask your college whether a lab or HPC cluster has NVIDIA GPUs, and whether
      Docker or an NVIDIA container runtime is allowed (clusters often use
      Apptainer/Singularity instead and the Aerial container may need adapting).
- [ ] Your 6G Developer Program membership may include access to GPU resources or
      credits. Check the member portal.
- [ ] Otherwise a rented cloud GPU instance works. Look for a Linux machine with
      root access (needed for Docker), a recent NVIDIA driver and enough disk.
- [ ] Free Colab (T4) is fine for Sionna and PyTorch work, but it does not give you
      Docker, so it is not suitable for the Aerial container.

## 2. Check the machine

```bash
nvidia-smi                  # GPU visible, driver version printed
docker --version
docker run --rm --gpus all ubuntu nvidia-smi   # container can see the GPU
git lfs version
df -h                       # the repo plus container image are large; leave tens of GB free
```

- [ ] Compare your GPU model and driver against the compatibility list in the
      Aerial documentation. Older GPUs may be unsupported.

## 3. Get and start Aerial

```bash
git clone --recurse-submodules https://github.com/NVIDIA/aerial-cuda-accelerated-ran.git
cd aerial-cuda-accelerated-ran
git lfs pull
./cuPHY-CP/container/run_aerial.sh      # starts the container
```

- [ ] Follow the pyAerial getting-started page inside the container to build or
      install pyAerial.
- [ ] Run one example notebook end to end before anything else (LDPC first, then
      channel estimation).

## 4. Then the Phase 3 projects

- [ ] **Project 3 (benchmark):** same LDPC decode or channel-estimation task in
      your NumPy code, in Sionna and in pyAerial. Record BLER, bits per second and
      time per slot. Use the same slots for all three.
- [ ] **Project 3b:** swap `NeuralChannelEstimator` from this repo in for the
      built-in estimator and re-measure BLER.

## What I could not verify

I have no GPU here, so none of the steps above were run. Commands are taken from
the repo's own instructions as noted in the roadmap; check them against the
current docs.
