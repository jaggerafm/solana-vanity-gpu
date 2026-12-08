# Solana Vanity Address Generator (CUDA)

Find Solana addresses that start or end with the text you choose, using your NVIDIA GPU.

![Screenshot](docs/screenshot.png)

- **Fast**: about 33 million keys per second on an RTX 3050 (a single CPU thread manages roughly 65 thousand).
- **No CUDA toolkit needed**: the app talks straight to the NVIDIA driver and ships a precompiled kernel.
- **Verified results**: every key the GPU reports is re-derived on the CPU with [solders](https://github.com/kevinheavey/solders) before it is shown.
- **Offline**: keys are generated locally and the app makes no network connections.
- Prefix and/or suffix, case-sensitive or not, exact difficulty and time estimates, CPU fallback when there is no NVIDIA GPU.

## Install

Download from the [latest release](../../releases/latest):

- `SolanaVanitySetup-x.y.z.exe` - installer (per-user, no admin rights needed)
- `Solana.exe` - portable single file, nothing to install

Requirements: Windows 10/11 64-bit. For GPU mode, an NVIDIA GPU with a current driver. The binaries are not code-signed, so Windows SmartScreen may ask you to confirm the first run.

The first GPU start takes a few seconds while a lookup table is built and cached in `%LOCALAPPDATA%\SolanaVanity`.

## Using it

1. Type what the address should start with and/or end with.
2. Press **Start**. The private key shown next to each address is the base58 secret key that wallets such as Phantom import.
3. **Save** writes the results to a text file. Anyone with a private key controls that wallet, so keep it private.

Good to know:

- Addresses are base58: the characters `0`, `O`, `I` and `l` never appear.
- Each extra character makes the search about 58 times longer (less with case-insensitive matching).
- Most addresses are 44 characters long and those can only start with `1`-`9` or `A`-`H`. A prefix starting with any later character only exists among the rarer 43-character addresses, so it is roughly 17 times harder. The difficulty shown in the app accounts for this.
- **GPU load**: *Balanced* keeps the desktop responsive, *Maximum* is a few percent faster.

## Run from source

```
pip install -r requirements.txt
python solana_vanity_gui.py
```

`nvidia-cuda-nvrtc-cu12` (in the requirements) compiles the kernel on first run; the result is cached.

`python solana_vanity_gui.py --selftest` checks the GPU engine without the UI and writes `selftest.txt` to `%LOCALAPPDATA%\SolanaVanity`.

## Build the exe and installer

```
python build.py
```

Produces `dist\Solana.exe` and, when [Inno Setup 6](https://jrsoftware.org/isinfo.php) is installed, `dist\SolanaVanitySetup-<version>.exe`.

## How it works

| File | Role |
| --- | --- |
| `solana_vanity_gui.py` | The window (customtkinter) |
| `vanity_engine.py` | Pattern logic, lookup-table generation, CUDA driver bindings (ctypes), CPU fallback |
| `vanity_kernel.cu` | The CUDA kernel |

For every launch the host draws 32 fresh random bytes from the OS. On the GPU each candidate goes through:

1. seed = SHA-256(random base ‖ counter)
2. scalar = clamp(SHA-512(seed)), as ed25519 requires
3. public key = scalar × base point, using a precomputed window table (one mixed point addition per 14-bit window, no doublings)
4. one shared field inversion per 32 keys (Montgomery's trick)
5. base58 digits, compared against per-position character masks

Matches come back as counters; the host rebuilds the seed, derives the keypair with solders and re-checks the address.

## License

[MIT](LICENSE). The field arithmetic follows the public-domain ed25519 "ref10" representation.
