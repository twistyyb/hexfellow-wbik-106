# Robot day runbook

How to set up the team's Ubuntu laptop and what to do, in order, with the real Maver X4. Written 2026-12-01 from Zi Wang's lab config (`configs/hardware/lab_robot/`, upstream commit `1195136`). Nothing here has been run on the robot yet; update this file after the first session.

## Why two folders

Zi's config has a source binding (`research_release.json`): SHA-256 hashes of 271 robot source and config files. Preflight refuses to run if any of them differ. Our `main` changes five of them for the whole-body work (`ik_core.py`, `motion_profile.py`, `simulation.py`, `scheduling.py`, `shm_comm.py`), so **preflight fails on our `main`**. Never edit the binding or disable the check.

So the laptop keeps two checkouts of the same clone:

| Folder | Commit | Use |
|---|---|---|
| `~/hexfellow-wbik-106` | our `main` | simulation, whole-body wiping, development |
| `~/hexfellow-robot` | Zi's `1195136`, untouched | real robot, arm-only mouse drag; passes preflight |

To run our own code on the robot later, Zi has to bind it (`python -m hexfellow_deploy.prepare_general_research` creates a binding from the current source). Ask before doing that.

## 1. Laptop setup (once, before robot day)

```bash
sudo apt-get update && sudo apt-get install -y build-essential libeigen3-dev git curl openssh-server
curl -LsSf https://astral.sh/uv/install.sh | sh     # then open a new terminal
git clone https://github.com/twistyyb/hexfellow-wbik-106.git ~/hexfellow-wbik-106
cd ~/hexfellow-wbik-106
./scripts/setup_sim.sh
git worktree add ~/hexfellow-robot 1195136
cd ~/hexfellow-robot
./scripts/setup_sim.sh
uv pip install --python .venv/bin/python --no-build-isolation -e '.[hardware]'
```

Check both work without the robot:

```bash
cd ~/hexfellow-wbik-106
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/mac_interactive_ik.py --headless 6
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/mac_interactive_ik.py --whole-body --table --trajectory configs/trajectories/wipe_lap_elbow_down.yaml
cd ~/hexfellow-robot
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/hexfellow-deploy --interactive-ik --no-camera --output "runs/sim_$(date +%Y%m%d_%H%M%S)"
```

The last one is the same mouse-drag viewer the robot uses, against the simulator. Practise with it: double-click a red sphere, Ctrl + right-drag to move, Space to hold, Q to quit.

Run the file-only preflight now too. It opens no devices and must print `"passed": true`:

```bash
cd ~/hexfellow-robot
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m hexfellow_deploy.cli \
  --interactive-ik --no-camera --preflight \
  --set deployment_config=configs/hardware/lab_robot/desktop.yaml \
  --set timing.control_period_s=0.01 \
  --output "runs/preflight_$(date +%Y%m%d_%H%M%S)"
```

### The team desktop (set up 2026-12-01)

`brybry@192.168.123.110`, Ubuntu 25.10, 16 cores, AMD GPU. Both checkouts are built and the robot SDK is installed in `~/hexfellow-robot`. The repo was pushed there from a Mac over SSH, since the desktop has no GitHub login.

The lab config's preflight imports the ZED head-camera SDK even with `--no-camera`, and the real SDK needs an NVIDIA GPU. So `~/projects/ZED_camera/.venv` holds a **stub** `pyzed.sl` that imports and raises on any use, which is enough for the preflight check. Nothing in the bound files changed. Always launch with `--no-camera` on this desktop. Delete `~/projects/ZED_camera` to undo; tell Zi it's there.

The robot cable is on `enp2s0` (not the config's default `enp3s0`); all three controllers answered ping there. The CPU runs in power-saving mode, and the sim logs about 20 "control budget exceeded" warnings a second (6-8 ms cycles); try the Performance power mode before a robot run.

## 2. Connecting to the robot

The robot talks to the laptop over **wired Ethernet** with IPv6 link-local addresses (UDP/KCP through the `hex-device` SDK). Wi-Fi is not used.

1. Plug the Ethernet cable from the robot into the laptop (a USB-Ethernet adapter is fine).
2. Find the wired interface: `ip -br link` (names like `enp3s0`, `eno1` or `enx...`).
3. `export HEXFELLOW_NET_INTERFACE=<that name>` in every terminal you launch from.
4. Check the link has an `fe80::` address: `ip -6 addr show dev $HEXFELLOW_NET_INTERFACE`. If Ubuntu keeps dropping the connection because there is no DHCP, set that connection's IPv4 to "Link-Local Only" (or "Disabled") in network settings.
5. The three controllers from `desktop.yaml` (they may not answer ping; the preflight and launch are the real test):

```bash
for ip in fe80::a8f6:6aff:fe1e:9bae fe80::5477:51ff:fe11:31f4 fe80::d02f:8fff:fe6e:2fe3; do
  ping -6 -c 2 "$ip%$HEXFELLOW_NET_INTERFACE"; done     # arm, theta (lift), base
```

## 3. On robot day, in order

Zi (or another supervisor) present for the first sessions. One person stands at the **physical E-stop** the whole time; Space, R and Q are software controls only.

1. **Before powering on:** clear the motion area. Note that the lift rises to its top when the robot powers on.
2. **Power on** the robot (Zi shows how). Find the E-stop and test that it works.
3. **Connect** (section 2) and run the **preflight** again; it must pass.
4. **Launch arm-only control:**

```bash
cd ~/hexfellow-robot
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m hexfellow_deploy.cli \
  --interactive-ik --no-camera --execute --confirm-onsite-ready \
  --set deployment_config=configs/hardware/lab_robot/desktop.yaml \
  --set timing.control_period_s=0.01 \
  --output "runs/interactive_real_$(date +%Y%m%d_%H%M%S)"
```

   Only the arms move: the lift holds its height and the base stays still.
5. **Check the display matches the robot** before any drag (arm poses, both TCP spheres).
6. **First drags:** a few centimetres, slowly, one arm. The IK accepts up to 2 m/s and the mouse is not slowed down. Release to hold.
7. **Quit** with Q. Copy the run folder (`runs/interactive_real_*`: `control.jsonl`, `interactive.jsonl`, `control_final.json`) into the team drive. These are our first hardware logs.
8. **Note what we saw:** faults, timing warnings, how closely measured joints followed references.

Stop and power down if anything moves unexpectedly, if the display disagrees with the robot, or on any fault you don't understand. Don't clear faults or rearm without Zi.

## 4. Questions for Zi

Keep it short; ask in person.

- Can we get our whole-body code bound for research runs (it changes five bound files), and what does Zi want to see first?
- Base and lift under our control: is there a supported path, and what speed limits does Zi want? (The lab config runs the base at 0.4 m/s at most.)
- The GP80s are not coming back; the UMI grippers hold the eraser. Can grip mode hold for a whole side (about 130 s) or a lap, and does the base E-stop cut the grippers' 12 V?
- How should we report or share logs after each session?
