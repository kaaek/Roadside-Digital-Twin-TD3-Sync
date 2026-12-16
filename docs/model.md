# Model and methods

## Scenario

A leader vehicle enters the defective zone (the stretch of highway covered by the failed RSU)
at slot 0 and leaves it after T slots of ζ = 1 s; at its default speed of 23 m/s and T = 40 the
zone is 920 m long. At slot 0, 19 other vehicles are spread uniformly over the zone, and in every
later slot a new vehicle enters with probability 0.475, which keeps the density constant. Every
vehicle other than the leader drives at a constant speed drawn uniformly in 23 ± 4 m/s.

Each vehicle carries a fixed number of sensors (4 by default) of different types, drawn at
random. Every sensor generates a new sample in each slot with probability p (0.3 by default,
Bernoulli). A new sample replaces the unsent one, and an upload consumes it. The default sensor
types (`leader_dt/constants.py`):

| Sensor type | Weight w_s | Size D_s (bits) | Processing (cycles/bit) | Sensing delay (slots) | Max AoI τ_s (slots) |
|---|---|---|---|---|---|
| Front camera | 10 | 3,000,000 | 500 | 0.033 | 5 |
| Radar | 6 | 400,000 | 100 | 0.05 | 5 |
| Engine temperature | 4 | 8,000 | 20 | 0.01 | 15 |
| Battery (BMS) | 3 | 16,000 | 30 | 0.01 | 10 |
| Tyre pressure | 2 | 1,000 | 10 | 0.01 | 30 |
| IMU | 1.5 | 10,000 | 50 | 0.01 | 5 |
| Ambient weather | 1.2 | 1,000 | 10 | 0.01 | 30 |
| Fuel level | 1 | 250 | 10 | 0.01 | 30 |

## Channel and processing

The vehicle-to-leader link follows the 3GPP TR 37.885 highway line-of-sight path loss
PL(d) = 32.4 + 20 log10(f_GHz) + 20 log10(d) dB at 5.9 GHz, with a 1.8 MHz sub-channel, 0.2 W
(23 dBm) transmit power and a noise density of −165 dBm/Hz (thermal noise plus a 9 dB noise
figure); the rate is the Shannon capacity. The leader's processor runs at 2 × 10⁹ cycles/s.

## Scheduling decision and constraints

In every slot the leader polls at most one sensor and uploads a fraction of its sample of at
least η = 0.8 (accuracy). A sensor can be polled only if its vehicle is in the zone, it holds a
sample, and its link can carry η of the sample within the slot. Uploaded data adds
κ_s × bits cycles to the leader's CPU backlog C, which is processed at the CPU rate:
C(t+1) = max(0, C(t) + added cycles − f ζ). The backlog must be empty when the leader leaves the
zone, and the AoI of each type should stay below its maximum τ_s.

## Age of information

The digital twin keeps one AoI value A_s per sensor type. Without a refresh it grows by one slot.
A successful upload resets it to the age of the uploaded sample plus the sensing delay plus the
upload time:

A_s(t+1) = a_i(t) + g_s + x_i(t) / (R_i(t) ζ)   if type s is refreshed through sensor i, A_s(t) + 1 otherwise.

The objective is the weighted AoI averaged over the slots,
(1/T) Σ_t Σ_s w_s A_s(t+1) / Σ_s w_s, the quantity reported as "Average Sum AoI".

## Methods

**Best provider.** Uploading exactly η of a sample is enough, since more data only lengthens the
upload and adds CPU work. Once a sensor type is chosen, the best sensor to poll is the one with
the smallest reset value (freshest sample, fastest upload) among those whose CPU work can still
be processed before the leader leaves (`leader_dt/providers.py`). This reduces the decision to
"which sensor type, or none".

**Offline MILP** (`leader_dt/policies/milp.py`). The whole problem over the T slots, with the
actual future samples, solved with HiGHS. The conditional AoI reset is linearized with big-M
constraints; the maximum-AoI constraint is soft with a large penalty so the problem stays
feasible when a type cannot be reached. The reduced model keeps, for each slot and sensor type,
the 3 uploads with the smallest reset value. It uses the future, so it is a benchmark.

**MPC.** Every slot, the same MILP is solved over the next 8 slots from the current state with
only what the leader knows: the samples held now and, for later slots, the expected age of each
sensor's latest sample under Bernoulli(p) generation, with at most one upload per sensor in the
window. The first decision is applied.

**Learned scheduler** (`leader_dt/environment.py`, `leader_dt/policies/learned.py`). A network
with two hidden layers of 128 ReLU units maps an observation of 195 values to a sensor type (or
idle); types without a provider are masked. Per sensor type the observation holds the AoI, the
weight, whether it can be refreshed, the best provider's reset value and CPU cost, the number of
providers, the time until its last carrier leaves, the weighted benefit of refreshing it now
w[(A+1)(A+2) − r(r+1)], and the quality of its best upload in each of the next 4 slots; three
global values give the time, the CPU backlog and the CPU capacity left. The network is trained
by behaviour cloning on 50 MPC-labelled episodes per setting (cross-entropy, Adam, learning rate
10⁻³, batch 256, 300 epochs). It decides in about 10 ms, against seconds for MPC.

**Max-AoI greedy.** Refresh the sensor type with the largest AoI, polling the closest vehicle that carries it.

**Proximity greedy.** Poll the closest vehicle that can be polled.

Both greedy rules consider only uploads whose CPU work can still be processed before the leader
leaves, first serve the types whose AoI would exceed τ_s in the next slot, and decide with the
plain AoI: the weights enter only the objective on which all methods are compared.
