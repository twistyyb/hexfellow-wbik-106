# Lab robot reference (Hexfellow Maver X4)

What we know about the physical robot and how it is set up, collected from Zi Wang's lab config (`configs/hardware/lab_robot/`), the SDK's startup log and our first sessions on 2026-12-01 (13 runs in `~/hexfellow-robot/runs/` on the team desktop). Use it to set up runs and to make the simulator match the robot. Labels as in `KNOWN_ISSUES.md`: [ran] measured on the robot, [cfg] read from a config, [log] from the SDK's own log.

## Hardware
| Part | Facts |
|---|---|
| Arms | Two 7-DoF arms on one controller. Joint limits after margins (rad): J1 ±2.78, J2 −1.19/1.99, J3 ±2.78, J4 −0.99/2.17, J5 ±2.69, J6 ±0.84, J7 ±0.77. SDK J1 range ±160.43°; startup refuses a joint within the endpoint margin (J1 beyond ±159.74°) [cfg][ran] |
| Arm torque | Peak 52 / 52 / 28 / 28 / 6.8 / 6.8 / 6.8 Nm (J1-J7), the deployment effort cap [cfg] |
| Arm speed | Manufacturer 6 / 6 / 6 / 6 / 12.56 / 12.56 / 12.56 rad/s; the IK caps J1-J2 at 2.54, J3-J4 at 2.59, J5-J7 at 8.59 rad/s [cfg] |
| MIT gains | kp 250 / 250 / 200 / 200 / 150 / 150 / 150, kd 9.75 / 9.75 / 4.875 / 4.875 / 2.44 / 2.44 / 2.44 (manufacturer recommendation with a GP80) [cfg] |
| Lift | Rises to the top at power-on and reads 0.422 m, its upper limit; held there in every mode (speed cap 0.025 m/s, manufacturer 0.24 m/s, payload 25 kg) [ran][cfg] |
| Base | Base controller connected and reporting odometry in every session. Deployment caps 0.4 m/s, 0.25 rad/s, 2.0 m/s² and 2.0 rad/s². Documented 2.0 m/s and 2.0 rad/s (operator-relayed 2.9 m/s). Never commanded to move yet [cfg][ran] |
| Grippers | GP80s removed on 2026-12-01 and not coming back. The hands now carry the UMI grippers 003L/003R (Gradient Robotics; two STS3250 servos, finger encoders and tip load cells each, on their own USB boards), shared with other groups. Driven by their host driver, not the Hexfellow SDK. No firmware watchdog: if the driver dies with torque on, only the E-stop cutting 12 V stops them. Every fault releases both. Both USB boards are on the team desktop (`/dev/serial/by-id/usb-Gradient_Robotics_UMI_gripper_<UID>-if00`, ttyACM0 = 003L, ttyACM1 = 003R on 2026-12-05); no gripper driver is installed there [ran: device listing only; driver code read] |
| Head camera | ZED in the config; not used (our desktop has no NVIDIA GPU, see the stub in `ROBOT_DAY.md`) |

## Firmware and SDK [log]
| Device | SDK name | Address (IPv6 link-local) | Firmware build |
|---|---|---|---|
| Arms (both) | `Arm_29` | `fe80::a8f6:6aff:fe1e:9bae`, ports 8439 and 9439 (one per arm) | `b02e014`, 2026-10-12 |
| Lift | `LinearLift_32` | `fe80::5477:51ff:fe11:31f4`, port 8439 | `d165185`, 2026-09-23 |
| Base | `Chassis_30` | `fe80::d02f:8fff:fe6e:2fe3`, port 8439 | `75e9f7e`, 2026-06-12 |

SDK `hex-device` 1.4.10, protocol 1.6, report rate 250 Hz. Each connection is a session; the SDK waits until it holds the device ("now holder is ID: 0, waiting..." then "You can control the arm now!").

## Network and host [ran]
- Wired Ethernet only, IPv6 link-local. The robot is on the desktop's `enp2s0` (the config defaults to `enp3s0`): set `HEXFELLOW_NET_INTERFACE=enp2s0`. 1 Gb/s full duplex, no errors.
- Ping: 0.25-0.30 ms minimum, 0.36-0.55 ms average, 1.0-1.4 ms maximum over 20 pings per controller.
- Team desktop: `brybry@192.168.123.110`, AMD Ryzen 9 PRO 8945HS (16 threads), 28 GB, Ubuntu 25.10, kernel 6.17, CPU governor `performance`, `ulimit -r` 95. The control processes still ran at normal priority (`scheduler 0`, `priority 0`) in every run, including after the limit was raised; why is not known yet.

## Mapping and calibration [cfg]
- Joint signs (both arms, J1-J7): +1, +1, −1, +1, −1, −1, −1. J1 offset +π/2 on the left arm, −π/2 on the right; all others 0.
- Lift position = SDK range maximum minus the SDK reading, zero offset 0. The config notes the lift direction and zero are a model convention, not verified.
- Base: SDK frame equals the model frame (yaw offset 0); odometry starts at zero where the robot powers on.
- Feedback policy `strict`, latency policy `hold-resume`; feedback must be under 100 ms old and within 50 ms skew; each command expires after 100 ms.
- Zi's review flags: mapping, MIT units and gains, lift stop and base axes checked; drive protection, disconnect stop, SDK startup and initialization stop not checked.
- Profile `x7-gp80-general-trajectory-sim-v2` (arm-only); `configs/hardware/wbik_robot/` is the same with the base enabled for `x7-gp80-whole-body-sim-v3`.

## Sessions on 2026-12-01 [ran]
| Run | Length | Result |
|---|---|---|
| `143647` | 0.5 s | Connected all devices and held; stopped because a leftover sim run held the dashboard port |
| `143832` | 15 ticks | Fault: right-arm command resent after its 100 ms deadline ("expired motion KCP retransmission replaced with brake"). CPU was in power-saving mode |
| `144059` | 179 s, 13,963 ticks | Mouse drags. Left J1 moved 207°; hand targets spanned 0.6 × 0.5 × 0.3 m. Fault: a left command beyond the SDK joint bounds |
| `144440` | 21 s | Holding; stopped by the physical E-stop |
| `144617`, `144947`, `145251` | 0 ticks | Refused at startup: left J1 at −160.3° to −160.4°, inside the endpoint margin. The arm had to be moved back by hand |
| `145458` | 0 ticks | Stopped with Ctrl-C |
| `145520` | 46 s, 3,765 ticks | Clean; small drags (16° maximum joint motion) |
| `150008` | 95 s, 7,609 ticks | Clean; small drags (9° maximum joint motion) |
| `152734` | 16 s, 1,240 ticks | Clean; small drags (21° maximum joint motion) |
| `152757` | 9 ticks | Fault while holding: left-arm command resent after its deadline (same "expired motion KCP retransmission" as `143832`), with the CPU in performance mode and nothing else running |
| `152830` | 252 s, 19,865 ticks | Longest run; drags up to 143° of joint motion. Fault: a base command resent after its deadline, 5 s after we started the test suite on the same desktop (our mistake; don't load the desktop during a run) |

Measured across the drag sessions:
- **Loop rate 78-84 Hz, not 100 Hz.** Median tick interval 12.3 ms, 99th percentile 19-21 ms, worst 37-56 ms; IK solve median 3.4 ms, worst 10.6 ms. "Control budget exceeded" on 0.2-3% of ticks.
- **Feedback age** when the IK runs: median 8 ms, worst 18-33 ms.
- **Joint tracking** (reference minus measured): median 0.1-0.6°, 99th percentile 0.3-2.3°, worst 3.9° during the large drags. Fastest measured joint 1.8 rad/s.
- **Late resends** ("expired motion KCP retransmission replaced with brake") ended 3 of 13 runs, on the right arm, the left arm and the base. One happened with the desktop idle and in performance mode, so timing settings alone don't prevent it; ask Zi.
- The jerky motion felt on the robot fits the uneven 12-56 ms tick spacing; the IK itself plans smooth 10 ms steps.

Lessons:
- Dragging an arm to a joint limit faults the run, and the next start is refused until the joint is moved back inside its margin.
- After an E-stop, release it, power-cycle, and check that no old run is still holding the devices or the dashboard port 8765.
- Run nothing heavy on the desktop (tests, sims, builds) while the robot is under control.
- A faulted run leaves its window open; press Q before starting the next run.

## For the simulator
To make sim runs look like the robot:
- Lift at 0.422 m and held; no grippers on the hands.
- Odometry starting at zero; base caps 0.4 m/s and 0.25 rad/s (the whole-body runtime applies them from the deployment config).
- Control ticks at about 80 Hz with occasional 40-55 ms gaps, and feedback about 8 ms old. The Mac sim runs an ideal 100 Hz; `run_trajectory.py --odom-delay` covers odometry delay but not tick jitter.
- Startup arm pose is whatever the arms were left in; the first clean session started from left [1.55, 1.53, −0.06, 0.02, 1.52, −0.17, −0.06] and right [−1.55, 1.53, 0.07, 0.01, −1.44, −0.64, 0.13] rad.
- The whole-body runtime (lock 3) ran 8 s in the desktop sim backend holding still with no fault; the base command stayed under 3 mm/s.

## Unknown
- Base odometry delay, rate and drift on the floor, and how fast the base really decelerates.
- Whether the loop can reach 100 Hz with real-time priority, and what limits it now.
- Lift direction and zero (unverified in the mapping).
- UMI gripper geometry, mass and TCP (3D files requested 2026-12-05), and whether the base E-stop cuts their 12 V.
