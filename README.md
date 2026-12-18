Apache 2.0

# Project change
https://github.com/SMQ-QuantLLM/Wid-Step-Quantum-Simulator

This is the 'complete' implementation of Wid, use this instead.

I am not responsible for any misuse.

# Note

In the latest version there is a cursed option called "Wid Jump", Wid Jump allows you to obtain the top 16 Amplitudes before the Oracle even finishes calculating them.

The biggest problem with simulating quantum computers on classical hardware is exponential scaling.

A traditional statevector simulator needs to track 2n complex amplitudes. 

At 60 qubits, that's over a quintillion amplitudes! Requiring approximately 16 exabytes of memory using double precision.

Wid begins by encoding a quantum circuit into a single integer register. 

It uses a reversible mathematical operation based on powers of three and modular arithmetic.

Because three is invertible modulo powers of two, the register can move forward or backward through its mathematical sequence without visiting every intermediate position.

A modular inverse allows multiple interfering contributions to be recovered through a single arithmetic operation.

Each successive term represents additional transitions through the encoded system. Positive, negative and complex contributions combine to produce quantum interference.

Wid's oracle identifies mathematical relationships between quantum states that allow entire groups of amplitudes, to be represented collectively.

Imagine a billion possible outcomes that fall into a few thousand groups with identical mathematical behavior. 

Wid can evolve those groups together while preserving their interference.

The final results, including amplitudes and measurement outcomes, are then stored in a single readable integer.

With Wid Step, I encode the calculation into a mathematical register whose positions are reversibly connected.

Because the register is cyclic, stepping backward once from its starting position takes me to the final position in its mathematical cycle.

Think of a clock. If you're standing at midnight and want to reach 11:59, you can either travel forward through the entire day or simply move backward one minute.

I can then extract the relevant information from the resulting integer.

While the oracle is still working, Wid then recovers the amplitudes through this alternative mathematical representation and does publish them before the oracle completes its ordinary readout! LOL

From the user's perspective, it resembles skipping to the last page of a book while someone else is still reading the first chapter.

It's a form of computational fast-forwarding through a reversible mathematical space.

# SMQ-Quantum-LLM

<img width="1904" height="1011" alt="image" src="https://github.com/user-attachments/assets/f97966d4-f1b2-4ed6-975c-255a16a46bd6" />


**SMQ-Quantum-LLM is a classical quantum circuit simulator that combines a PyTorch model with Triple, a geometric engine for tracking phase, parity, and interference.** Give it an OpenQASM 2 circuit and you can sample bitstrings, inspect complex amplitudes, or compare predictions with a reference simulator.

[Quick start](#quick-start) · [Python API](#python-api) · [How Triple works](#how-triple-works) · [Experiments](#experiments) · [Training and refinement](#training-and-refinement)

**Why can 2,048 qubits be easier than 200?** In one experiment, Triple represented a highly entangled state with $2^{2048}$ nonzero amplitudes using about 1.5 MiB of register data. In a 200-qubit random circuit, the engine could draw samples while the complete interference sum for a single output remained out of reach. The cost depends on how many independent choices must be tracked together to answer a particular question.

## Quick start

Extract the project and open a terminal in the directory containing `gui.py` and `requirements.txt`. You can rename that directory. The engine runs on a CPU and can use CUDA for supported PyTorch operations. The examples were tested on Linux with Python 3.14, PyTorch 2.14, and NumPy 2.5.

### Windows

In PowerShell, create a virtual environment and use its Python interpreter for both installation and launch.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe gui.py
```

If `py` is unavailable, use `python -m venv .venv` for the first command. For subsequent launches, run just the last command. Use `.\.venv\Scripts\python.exe` in place of `python` in the examples below.

**If the window opens and immediately closes**, run the launch command from an open PowerShell window to keep the error visible. To check the installed dependencies, run `.\.venv\Scripts\python.exe -m pip check`. A missing module, a DLL load failure, and a Qt startup error can all close the window.

### Linux and macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python gui.py
```

### Open a circuit

Studio also has a Tkinter fallback. Choose **English** or **简体中文** from the language menu. You can edit OpenQASM, preview gates, inspect phase-colored amplitudes, and export results to CSV.

**Choose a checkpoint before interpreting predictions.** Studio starts with an untrained model if you launch it without weights. Open **Model** to load a trusted `.pt` checkpoint or use **Quick train** for an in-memory experiment. The examples below use `runs/nice/precision.pt`. If your download contains only source code, [create a checkpoint](#training-and-refinement) and substitute its path.

### A Bell pair and a phase you can see

Choose **Bell Pair (2Q)** in Studio or save this circuit as `bell.qasm`.

```qasm
OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];

h q[0];
cx q[0],q[1];
measure q -> c;
```

The first command validates the circuit without weights. The second draws 1,024 shots and compares the model distribution with the reference.

```bash
python smq_llm.py qasm --file bell.qasm --parse-only
python smq_llm.py qasm --file bell.qasm --checkpoint runs/nice/precision.pt --shots 1024 --seed 42 --compare --device cpu
```

The ideal outcomes are `00` and `11`, each with probability ½. On CPU, the example checkpoint produced `00` 500 times and `11` 524 times. Finite samples fluctuate even when the predicted probabilities agree with the reference.

Now insert `z q[0];` just before measurement. The counts have the same distribution, but the amplitude of `11` changes sign. To reveal that sign in the counts, add `cx q[0],q[1];` followed by `h q[0];` immediately before measurement in each version.

| Circuit before decoding | Ideal amplitude of `00` | Ideal amplitude of `11` | Ideal result after decoding |
|---|---:|---:|---|
| Bell pair | $1/\sqrt{2}$ | $1/\sqrt{2}$ | `00` |
| Bell pair with Z on qubit 0 | $1/\sqrt{2}$ | $-1/\sqrt{2}$ | `10` |

**Bit order matters.** The leftmost output bit is `q[0]`. The parser validates measurement statements, and the engine reads the full register at the end in wire order. Classical register remapping and mid-circuit collapse are outside this model. The parser supports custom gate definitions and rejects `if`, `reset`, and `opaque`.

## Python API

This example reads the original Bell circuit, samples it, and asks for two complex amplitudes. The `smq_llm` entry point works in a flat source download. In the packaged layout, `SMQLLM` exports the same simulator and parser.

```python
from pathlib import Path
from smq_llm import LLMQuantumSimulator, circuit_from_qasm

sim = LLMQuantumSimulator.from_checkpoint("runs/nice/precision.pt", device="cpu")
source = Path("bell.qasm").read_text(encoding="utf-8")
circuit, n = circuit_from_qasm(source)

counts = sim.execute(circuit, n_qubits=n, shots=1024, seed=42)
words = ["00", "11"]
amps, info = sim.neural_amplitudes_for_bitstrings(
    circuit, words, n_qubits=n, return_info=True
)

print(counts)
print(amps)
print(info["truncations"])
```

### Choose a readout

| Question | Method | What to expect |
|---|---|---|
| Which outcomes occur? | `sim.execute(circuit, shots=1024)` | Standard sampling with the evolved register and learned conditional readout. |
| Can I sample a difficult circuit with limited memory? | `sim.execute(circuit, triple_moments=5)` | Triple uses a direct or global parity calculation where possible, then local correlations where needed. Sampling can be approximate. |
| What are the amplitudes of selected outputs? | `sim.neural_amplitudes_for_bitstrings(circuit, words, return_info=True)` | Complex estimates from learned gates, with bond truncation diagnostics. |
| Can Triple resolve the phases directly? | `sim.amplitudes_for_bitstrings(circuit, words, triple=True, canonical_phase=False)` | Direct or fitted complex amplitudes. The engine reports when the sum cannot be completed within budget. |
| What is the complete small-circuit result? | `sim.distribution(circuit)` or `sim.amplitudes(circuit)` | One value per basis state. Both arrays grow as $2^n$. |
| What can I learn about individual wires? | `sim.observables(circuit)` | Per-qubit predictions including X, Y, Z, and neighboring ZZ correlations. |

Use `canonical_phase=False` when comparing phases across separate Triple requests. The default rotates each returned set so its largest amplitude is real and nonnegative.

## How Triple works

The [neural model](model.py) reads gate identities, angles, and wire indices. Its gate synthesizer predicts the real and imaginary entries of a $2 \times 2$ or $4 \times 4$ matrix. The [Triple register](triple_register.py) composes these operators across the circuit. A causal decoder can adjust the probability of the next bit using the bits already sampled.

The same gate weights apply at every wire position. This lets the engine run circuits much wider than those used for training. Accuracy still depends on the gates, the depth, and the readout.

### Three coordinates for two wires

The [Triple TripleTriple geometry](tetrahedron.py) represents bits $a$ and $b$ by the signs $x=(-1)^a$ and $y=(-1)^b$. A third coordinate $xy=(-1)^{a\oplus b}$ records their parity. The four possible triples form the vertices of a tetrahedron.

| Bits | $x$ | $y$ | $xy$ |
|:---:|---:|---:|---:|
| `00` | +1 | +1 | +1 |
| `01` | +1 | −1 | −1 |
| `10` | −1 | +1 | −1 |
| `11` | −1 | −1 | +1 |

A CNOT from the first wire to the second replaces $b$ with $a\oplus b$. In these coordinates it simply swaps $y$ and $xy$. After many gates, one coordinate can encode a parity across hundreds of wires. Triple can combine phase factors that depend on the same parity.

### One amplitude from a compact rule

In the [2,048-qubit example](work/phase_2048.qasm), each wire receives a Hadamard and a T gate. Then 4,096 controlled-Z gates link the two halves of the register. For any output string $b$, the ideal amplitude is

$$
\psi(b)=2^{-1024}
\exp\!\left(\frac{i\pi}{4}\sum_j b_j\right)
(-1)^{\sum_{(u,v)\in E}b_u b_v}.
$$

Count the ones in $b$ to get the T-gate phase. Then flip the sign for every link in $E$ whose endpoints are both one. This takes a single pass over the bits and links, even though every possible output has a nonzero amplitude.

### When histories interfere

Adding a final layer of Hadamards changes the calculation. Many histories can now reach the same output, and their complex amplitudes must be added before squaring. Sometimes an entire sum reduces to a constraint. For a binary parity $p$,

$$
1+(-1)^p =
\begin{cases}
2 & p=0,\\
0 & p=1.
\end{cases}
$$

That identity eliminates a hidden binary choice. For repeated controlled-Z grids, Triple can also join the two ends of a connection together. This operation combines the external parities at the two endpoints into a four-entry table. Changing the parity basis can further reduce the number of independent coordinates that survive a join.

### Where the exponential cost remains

A dense complex128 statevector needs $16 \times 2^n$ bytes. At 40 qubits that is 16 TiB. Triple can avoid allocating this vector when a compact description survives through readout. A dense intermediate table over $w$ independent binary coordinates still needs $2^w$ entries. Streaming parts of a sum saves memory at the cost of additional work.

The default tensor workspace is `SMQ_TENSOR_MB=5120`, measured in MiB per register. Model weights, runtime allocations, and other registers also use memory. Increasing this setting can permit wider calculations, but each additional independent binary coordinate doubles a dense table.

## Reading the results

**Sampling.** Studio offers Standard sampling and two approximate Triple modes. On the command line, add `--triple-moments 4` or `--triple-moments 5` to the `qasm` command. The order limits the size of the local groups used in the approximation. Recovered global parity constraints can span more wires. For example, a uniform distribution over even-parity six-bit strings looks uniform on every five-bit subset. A single global equation fixes the sixth bit once the first five are known.

**Neural amplitudes.** A separate matrix product state applies the learned gates and normalizes across the predicted state. Each site can hold one or two wires. The default `max_bond=32` retains up to 32 Schmidt values between sites. Increasing it preserves more correlations at higher cost. `max_bond=None` removes the rank cap subject to available workspace. A truncation count tells you how often the estimator discarded directions. It cannot quantify the resulting fidelity.

**Studio comparisons.** In Standard mode, Studio computes the full model amplitude vector through 12 qubits. With comparison enabled, it can show reference amplitudes through 12 qubits and reference probabilities through 20. Above 12 qubits, Standard mode rescales displayed amplitudes over a sampled subset. Triple mode keeps the original scale of available estimates. Its shots and neural amplitudes come from separate calculations, so sampled frequencies and squared amplitude magnitudes can differ.

**Accuracy.** The CLI flag `--compare` reports total variation distance (TVD) between the standard model distribution and the reference for up to 20 qubits. Zero means agreement. This comparison does not score the approximate sampler. State fidelity measures squared overlap and is sensitive to relative phase. The Bell example shows why perfect agreement in one measurement basis can coexist with zero state fidelity.

## Experiments

The following project runs used `precision.pt`. Links point to the saved results in the full repository.

| Circuit | Result | What was checked |
|---|---|---|
| [2,048-qubit phase circuit](work/triangle_results.json) | 5,001 parity factors and 1,546,552 bytes of register data | The ideal state has Schmidt rank $2^{1024}$ across the middle cut. The benchmark checked the controlled-Z phase pattern algebraically and probed 64 amplitudes. The memory figure excludes the model and runtime. |
| [1,024-qubit Bell mirror](work/bell_mirror_1024_precision_o5.csv) | All 4,096 shots matched the expected bitstring | A [separate verifier](work/check_bell_mirror_1024.py) derives the decoded output from the paired gates. This tests one deterministic outcome. |
| [729-qubit triangle circuit](work/triangle_results.json) | 1,458 Pauli observables per layout, with a peak table of 1,024 entries | Two wire layouts gave a squared overlap of approximately 0.99999999999988 with the analytic target. |
| [200-qubit random circuit](work/rcs_200_sampling.json) | 4,096 distinct outputs in 4,096 order-five shots | The 20-cycle circuit contains 6,250 gates. Full-distribution fidelity remains unknown. |
| [Factoring 21](work/factor_21.json) | 67 of 256 shots yielded a candidate period of six | Classical verification recovered factors 3 and 7. The demonstration uses one work qubit per residue, which limits its scale. |

The 200-qubit case illustrates the difference between sampling and resolving a complex amplitude. A [junction calculation](work/rcs_200_junctions.json) reduced 4,200 internal signs to 861, yet one planned join still needed 52 independent parities. A dense complex128 table at that width would take **64 PiB**. The [neural estimator](work/rcs_200_paired_amplitudes.csv) returned 16 amplitudes and reported 4,250 bond truncations. Their full-circuit accuracy remains unverified.

## Training and refinement

The example checkpoint contains 578,465 parameters. Its training configuration used 5,000 synthetic circuits with two to six qubits and up to 24 gates. The reference simulator provides gate matrices, observables, and measurement targets. A positive `--sv-dynamics-weight` adds supervision from the complete reference state after each gate, so the model can learn relative phase throughout the circuit.

<details>
<summary>Run a small CPU training, evaluation, and refinement example</summary>

This one-epoch run checks the workflow. Reproducing the example checkpoint requires more training and calibration.

```bash
python smq_llm.py train --out-dir runs/example --max-qubits 6 --max-gates 24 \
  --train-circuits 64 --val-circuits 16 --epochs 1 --d-model 64 \
  --heads 4 --layers 2 --sv-dynamics-weight 1.0 --device cpu

python smq_llm.py eval --checkpoint runs/example/last.pt --circuits 16 --device cpu

python smq_llm.py refine --checkpoint runs/example/last.pt \
  --output runs/example/refined.pt --sv-steps 1

python gui.py --checkpoint runs/example/refined.pt
```

To continue training from `last.pt`, increase the total epoch count and add `--resume auto` to the training command. Refinement calibrates the model and saves a separate checkpoint. Choose an unused output name for each refinement run.

</details>
