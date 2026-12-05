"""Sentinel-1 Level-0: the instrument source packets of a measurement file (S1-IF-ASD-PL-0007, issue 13).

parse_packets reads the primary and secondary headers of every space packet in a measurement .dat file into
arrays (times, radar configuration, swath, signal type, number of quads, user-data offsets). decode_user_data
turns the user data of selected packets into complex samples: the four channels IE, IO, QE, QO (even and odd
samples' in-phase and quadrature parts), each a sequence of BAQ blocks of 128 codes; in FDBAQ (format D) each
IE block starts with a 3-bit bit-rate code and each QE block with an 8-bit threshold index, the codes are a sign
bit and a Huffman-coded magnitude (one tree per bit-rate code), and a sample is reconstructed either simply
(the magnitude, or a parameter A or B at the largest magnitude) or normally (a normalised reconstruction level
times the sigma factor of the threshold index); in BAQ (format C) the codes are fixed width; in bypass and
decimation-only data (formats A and B) they are 10 bits. The decoder is C++ (compiled on first use like the CPU
kernels). orbit_from_packets assembles the sub-commutated position and velocity records (one every 64 packets)
into state vectors on GPS time, the time base of the packet datation.

The radar timing conventions used by io.read_sentinel1: a packet's time stamp is latched T_LATCH (1.439 us) before
the rising edge of the packet's own transmit pulse (ESA's Level 1 Detailed Algorithm Definition, 9.23.2); the data
of the packet are the echo of the pulse transmitted RANK pulse repetition intervals before that one, so the echo's
transmit time is the stamp plus T_LATCH less RANK * PRI, and sample 0 of the window lies RANK * PRI + SWST +
320 / (8 f_ref) after that pulse (SWST from the pulse's rising edge to the window's, then the decimation filter's
suppressed transient); the chirp starts at TXPSF relative to the carrier and sweeps at TXPRR for TXPL. ESA's
processor treats the stamp as the receive time of the window's first sample unless its instrument timing correction
is applied (9.23.1, 9.23.2), which puts the azimuth times of a Level-1 product SWST + T_LATCH, about 0.8 m of
track, before the physical ones.
"""
import ctypes
import os

import numpy as np

C = 299792458.0
F_REF = 37.53472224e6                       # Hz, the instrument's reference frequency
F_CARRIER = 5.405000454334350e9             # Hz, the radar frequency of ESA's products and TOPS deramping note
T_SUPPRESSED = 320.0 / (8.0 * F_REF)        # s, decimation filter transient at the start of the sampling window
T_LATCH = 1.439e-6              # the time stamp's latch event before the rising edge of the transmit pulse (DAD 9.23.2)
DECIMATION = {0: (3, 4), 1: (2, 3), 3: (5, 9), 4: (4, 9), 5: (3, 8), 6: (1, 3), 7: (1, 6), 8: (3, 7), 9: (5, 16), 10: (3, 26), 11: (4, 11)}
SIGNAL_TYPES = {0: 'echo', 1: 'noise', 8: 'tx cal', 9: 'rx cal', 10: 'epdn cal', 11: 'ta cal', 12: 'apdn cal', 15: 'txh cal iso'}
# Sentinel-1C and 1D (S1CD-IF-ASD-IF01-0005 issue 2): 11 is tx cal iso, and there are no ta and apdn calibration pulses
SIGNAL_TYPES_CD = {0: 'echo', 1: 'noise', 8: 'tx cal', 9: 'rx cal', 10: 'epdn cal', 11: 'tx cal iso'}
# the swath numbers of the echo packets of the burst modes (the IW subswaths as the 2026 datatakes number them; the
# calibration packets between bursts carry other numbers)
SWATH_NAMES = {10: 'IW1', 11: 'IW2', 12: 'IW3', 20: 'EW1', 21: 'EW2', 22: 'EW3', 23: 'EW4', 24: 'EW5'}
# ESA's burst cycle and the time from the ascending node to the first burst cycle of the burst ID grid (Level 1
# Detailed Algorithm Definition, table 9-7), s, and the orbit's repeat period over its 175 orbits
BURST_CYCLE = {'IW': 2.758273, 'EW': 3.038376}
BURST_ID_PRE = {'IW': 2.299849, 'EW': 2.299970}
ORBIT_PERIOD = 12 * 24 * 3600 / 175
# the azimuth steering per azimuth beam address (rad): the addresses of a TOPS burst step by one at a uniform rate,
# and the ratio of ESA's annotated steering rate (IW SLC productInformation/azimuthSteeringRate) to that rate is
# 0.0079998, 0.0080000 and 0.0080003 degrees per address for IW1 to IW3 on an S1D datatake of 2026
ABA_STEP = np.radians(0.008)

# Table 5.2-1: simple reconstruction parameters A (BAQ) and B (FDBAQ) by threshold index
A_BAQ = {3: [3.0, 3.0, 3.12, 3.55], 4: [7.0, 7.0, 7.0, 7.17, 7.4, 7.76],
         5: [15.0, 15.0, 15.0, 15.0, 15.0, 15.0, 15.44, 15.56, 16.11, 16.38, 16.65]}
B_FDBAQ = [[3.0, 3.0, 3.16, 3.53], [4.0, 4.0, 4.08, 4.37], [6.0, 6.0, 6.0, 6.15, 6.5, 6.88],
           [9.0, 9.0, 9.0, 9.0, 9.36, 9.5, 10.1], [15.0, 15.0, 15.0, 15.0, 15.0, 15.0, 15.22, 15.5, 16.05]]
# Table 5.2-2: normalised reconstruction levels by magnitude code
NRL_BAQ = {3: [0.2490, 0.7681, 1.3655, 2.1864], 4: [0.1290, 0.3900, 0.6601, 0.9471, 1.2623, 1.6261, 2.0793, 2.7467],
           5: [0.0660, 0.1985, 0.3320, 0.4677, 0.6061, 0.7487, 0.8964, 1.0510, 1.2143, 1.3896, 1.5800, 1.7914, 2.0329, 2.3234, 2.6971, 3.2692]}
NRL_FDBAQ = [[0.3637, 1.0915, 1.8208, 2.6406], [0.3042, 0.9127, 1.5216, 2.1313, 2.8426],
             [0.2305, 0.6916, 1.1528, 1.6140, 2.0754, 2.5369, 3.1191],
             [0.1702, 0.5107, 0.8511, 1.1916, 1.5321, 1.8726, 2.2131, 2.5536, 2.8942, 3.3744],
             [0.1130, 0.3389, 0.5649, 0.7908, 1.0167, 1.2428, 1.4687, 1.6947, 1.9206, 2.1466, 2.3725, 2.5985, 2.8244, 3.0504, 3.2764, 3.6623]]
# Table 5.2-3: sigma factors by threshold index (the printed table to two decimals: 0.6267 steps to index 99,
# 62.98 then 1.2533 steps, 255.99 at the end)
SIGMA = np.array([round(i * 0.6267, 2) if i <= 99 else min(255.99, round(62.98 + (i - 100) * 1.2533, 2)) for i in range(256)])
# the Huffman codes of the five bit-rate codes (Fig. 4-7 to 4-11; checked against a public decoder on real data),
# magnitude code by code word
HUFFMAN = [['0', '10', '110', '111'], ['0', '10', '110', '1110', '1111'],
           ['0', '10', '110', '1110', '11110', '111110', '111111'],
           ['00', '01', '10', '110', '1110', '11110', '111110', '1111110', '11111110', '11111111'],
           ['00', '010', '011', '100', '101', '1100', '1101', '1110', '11110', '111110', '11111100', '11111101', '111111100', '111111101',
            '111111110', '111111111']]
SIMPLE_THRESHOLD_FDBAQ = [3, 3, 5, 6, 8]            # simple reconstruction for THIDX up to this value, by BRC
SIMPLE_THRESHOLD_BAQ = {3: 3, 4: 5, 5: 10}

_SRC = r'''
#include <cmath>
#include <cstdint>
#include <cstring>
struct Bits { const uint8_t* p; long n; long pos; bool bad;
  Bits(const uint8_t* p_, long n_) : p(p_), n(n_), pos(0), bad(false) {}
  inline unsigned bit() { if (pos >= 8 * n) { bad = true; return 0; } unsigned b = (p[pos >> 3] >> (7 - (pos & 7))) & 1; ++pos; return b; }
  inline unsigned bits(int k) { unsigned v = 0; for (int i = 0; i < k; ++i) v = (v << 1) | bit(); return v; }
  inline void align16() { pos = (pos + 15) & ~15L; }
};
// Huffman tries: node i has children kid[i][0], kid[i][1]; a leaf stores -(mcode + 1)
static int kid[5][64][2]; static int built = 0;
static const char* codes[5][16] = {
  {"0", "10", "110", "111"},
  {"0", "10", "110", "1110", "1111"},
  {"0", "10", "110", "1110", "11110", "111110", "111111"},
  {"00", "01", "10", "110", "1110", "11110", "111110", "1111110", "11111110", "11111111"},
  {"00", "010", "011", "100", "101", "1100", "1101", "1110", "11110", "111110", "11111100", "11111101", "111111100", "111111101", "111111110", "111111111"}};
static const int ncodes[5] = {4, 5, 7, 10, 16};
static void build() {
  if (built) return;
  for (int t = 0; t < 5; ++t) {
    int nn = 1; memset(kid[t], 0, sizeof(kid[t]));
    for (int m = 0; m < ncodes[t]; ++m) {
      int node = 0; const char* c = codes[t][m];
      for (int i = 0; c[i]; ++i) {
        int b = c[i] - '0';
        if (c[i + 1] == 0) { kid[t][node][b] = -(m + 1); }
        else { if (kid[t][node][b] == 0) kid[t][node][b] = nn++; node = kid[t][node][b]; }
      }
    }
  }
  built = 1;
}
static inline int huff(Bits& r, int brc) {
  int node = 0;
  for (int i = 0; i < 16; ++i) { int nx = kid[brc][node][r.bit()]; if (nx < 0) return -nx - 1; node = nx; if (r.bad) return 0; }
  r.bad = true; return 0;
}
static const double A3[4] = {3.0, 3.0, 3.12, 3.55}, A4[6] = {7.0, 7.0, 7.0, 7.17, 7.4, 7.76},
  A5[11] = {15.0, 15.0, 15.0, 15.0, 15.0, 15.0, 15.44, 15.56, 16.11, 16.38, 16.65};
static const double B0[4] = {3.0, 3.0, 3.16, 3.53}, B1[4] = {4.0, 4.0, 4.08, 4.37}, B2[6] = {6.0, 6.0, 6.0, 6.15, 6.5, 6.88},
  B3[7] = {9.0, 9.0, 9.0, 9.0, 9.36, 9.5, 10.1}, B4[9] = {15.0, 15.0, 15.0, 15.0, 15.0, 15.0, 15.22, 15.5, 16.05};
static const double* BT[5] = {B0, B1, B2, B3, B4}; static const int bthr[5] = {3, 3, 5, 6, 8}, bmax[5] = {3, 4, 6, 9, 15};
static const double N3[4] = {0.2490, 0.7681, 1.3655, 2.1864}, N4[8] = {0.1290, 0.3900, 0.6601, 0.9471, 1.2623, 1.6261, 2.0793, 2.7467},
  N5[16] = {0.0660, 0.1985, 0.3320, 0.4677, 0.6061, 0.7487, 0.8964, 1.0510, 1.2143, 1.3896, 1.5800, 1.7914, 2.0329, 2.3234, 2.6971, 3.2692};
static const double F0[4] = {0.3637, 1.0915, 1.8208, 2.6406}, F1[5] = {0.3042, 0.9127, 1.5216, 2.1313, 2.8426},
  F2[7] = {0.2305, 0.6916, 1.1528, 1.6140, 2.0754, 2.5369, 3.1191},
  F3[10] = {0.1702, 0.5107, 0.8511, 1.1916, 1.5321, 1.8726, 2.2131, 2.5536, 2.8942, 3.3744},
  F4[16] = {0.1130, 0.3389, 0.5649, 0.7908, 1.0167, 1.2428, 1.4687, 1.6947, 1.9206, 2.1466, 2.3725, 2.5985, 2.8244, 3.0504, 3.2764, 3.6623};
static const double* FT[5] = {F0, F1, F2, F3, F4};
static inline double sigma(int thidx) { double v = thidx <= 99 ? thidx * 0.6267 : 62.98 + (thidx - 100) * 1.2533; if (v > 255.99) v = 255.99; return std::round(v * 100.0) / 100.0; }
static inline double recon_fdbaq(int brc, int thidx, int sign, int m) {
  double v;
  if (thidx <= bthr[brc]) v = (m < bmax[brc]) ? (double)m : BT[brc][thidx];
  else v = FT[brc][m] * sigma(thidx);
  return sign ? -v : v;
}
static inline double recon_baq(int nbits, int thidx, int sign, int m) {
  double v; int thr = nbits == 3 ? 3 : (nbits == 4 ? 5 : 10); int mx = (1 << (nbits - 1)) - 1;
  if (thidx <= thr) v = (m < mx) ? (double)m : (nbits == 3 ? A3[thidx] : (nbits == 4 ? A4[thidx] : A5[thidx]));
  else v = (nbits == 3 ? N3[m] : (nbits == 4 ? N4[m] : N5[m])) * sigma(thidx);
  return sign ? -v : v;
}
// one packet: user data p[n], nq quads, baq mode; writes 2 nq complex samples (re, im interleaved) to out;
// returns 0, or 1 if the bit stream ran out (the samples are then partial)
extern "C" int decode_packet(const uint8_t* p, long n, int nq, int baqmod, float* out) {
  build();
  Bits r(p, n);
  int nb = (nq + 127) / 128;
  if (nb > 512 || nq > 65536) return 2;
  int brc[512]; int thidx[512];
  // first pass: the sign and magnitude code of every sample per channel (0 IE, 1 IO, 2 QE, 3 QO); the threshold
  // index of a block is only known after the QE channel, so values are reconstructed afterwards
  static thread_local uint8_t sgn[4][65536]; static thread_local uint16_t mag[4][65536];
  for (int ch = 0; ch < 4; ++ch) {
    int k = 0;
    for (int b = 0; b < nb; ++b) {
      int cnt = (b == nb - 1) ? (nq - 128 * b) : 128;
      if (baqmod >= 12) {                                   // FDBAQ
        if (ch == 0) { brc[b] = r.bits(3); if (brc[b] > 4) { r.bad = true; brc[b] = 0; } }
        if (ch == 2) thidx[b] = r.bits(8);
        for (int i = 0; i < cnt; ++i) { sgn[ch][k] = r.bit(); mag[ch][k] = huff(r, brc[b]); ++k; }
      } else if (baqmod >= 3 && baqmod <= 5) {              // BAQ: sign + (nbits - 1) magnitude bits
        if (ch == 2) thidx[b] = r.bits(8);
        for (int i = 0; i < cnt; ++i) { sgn[ch][k] = r.bit(); mag[ch][k] = r.bits(baqmod - 1); ++k; }
      } else {                                              // bypass / decimation only: 10-bit sign + magnitude
        for (int i = 0; i < cnt; ++i) { sgn[ch][k] = r.bit(); mag[ch][k] = r.bits(9); ++k; }
      }
    }
    r.align16();
  }
  for (int ch = 0; ch < 4; ++ch) {
    for (int i = 0; i < nq; ++i) {
      int b = i >> 7; double v;
      if (baqmod >= 12) v = recon_fdbaq(brc[b], thidx[b], sgn[ch][i], mag[ch][i]);
      else if (baqmod >= 3 && baqmod <= 5) v = recon_baq(baqmod, thidx[b], sgn[ch][i], mag[ch][i]);
      else v = sgn[ch][i] ? -(double)mag[ch][i] : (double)mag[ch][i];
      // even sample i: IE (ch 0) real, QE (ch 2) imaginary; odd sample i: IO (ch 1) real, QO (ch 3) imaginary
      int o = (ch & 1) ? 4 * i + 2 : 4 * i;
      out[o + (ch >> 1)] = (float)v;
    }
  }
  return r.bad ? 1 : 0;
}
'''
_lib = None


def _decoder():
    global _lib
    if _lib is None:
        from ._build import shared_object, default_flags
        L = ctypes.CDLL(shared_object('s1_decode', _SRC, default_flags() + ['-std=c++17']))
        L.decode_packet.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        L.decode_packet.restype = ctypes.c_int
        _lib = L
    return _lib


def parse_packets(data):
    """The headers of every space packet in a Level-0 measurement file (bytes or a memory map): a dict of arrays
    over packets (offset and length of the packet, user-data offset and length, coarse and fine time as GPS seconds
    in `time`, data take id, ecc number, test mode, rx channel id, instrument configuration id, sub-commutation word
    index and word, space packet count, pri count, error flag, baq mode, baq block length, range decimation, rx gain
    in dB, tx ramp rate in Hz/s, tx pulse start frequency in Hz, tx pulse length in s, rank, pri, swst and swl in s,
    polarisation code, elevation and azimuth beam addresses, calibration mode, tx pulse number, signal type, swap
    flag, swath number, number of quads)."""
    buf = np.frombuffer(data, np.uint8)
    n = len(buf)
    offsets = []
    pos = 0
    while pos + 6 <= n:
        pdl = int(buf[pos + 4]) << 8 | int(buf[pos + 5])
        length = 6 + pdl + 1
        if pos + length > n:
            break
        offsets.append(pos)
        pos += length
    off = np.array(offsets, np.int64)
    P = len(off)
    h = np.stack([buf[off + k] for k in range(68)], 1).astype(np.int64)      # the 6 + 62 header octets of every packet
    be = lambda a, b: sum(h[:, k] << (8 * (b - k)) for k in range(a, b + 1))
    pdl = be(4, 5)
    out = dict(offset=off, length=6 + pdl + 1, user_offset=off + 68, user_length=pdl + 1 - 62,
               version=h[:, 0] >> 5, packet_type=(h[:, 0] >> 4) & 1, secondary_header=(h[:, 0] >> 3) & 1, apid=be(0, 1) & 0x7FF,
               sequence_flags=h[:, 2] >> 6, sequence_count=be(2, 3) & 0x3FFF,
               coarse_time=be(6, 9), fine_time=be(10, 11), sync=be(12, 15), data_take_id=be(16, 19), ecc=h[:, 20],
               test_mode=(h[:, 21] >> 4) & 7, rx_channel=h[:, 21] & 0xF, icid=be(22, 25),
               subcom_index=h[:, 26], subcom_word=be(27, 28), packet_count=be(29, 32), pri_count=be(33, 36),
               error_flag=h[:, 37] >> 7, baq_mode=h[:, 37] & 0x1F, baq_block_length=8 * (h[:, 38] + 1), range_decimation=h[:, 40],
               rx_gain_db=-0.5 * h[:, 41], rank=h[:, 49] & 0x1F)
    out['time'] = out['coarse_time'] + (out['fine_time'] + 0.5) / 65536.0      # the packet protocol's interpretation of the fine time code
    txprr_code, txpsf_code = be(42, 43), be(44, 45)
    s_prr = np.where(txprr_code >> 15 == 1, 1.0, -1.0)
    out['tx_ramp_rate'] = s_prr * (txprr_code & 0x7FFF) * F_REF ** 2 / 2 ** 21
    s_psf = np.where(txpsf_code >> 15 == 1, 1.0, -1.0)
    out['tx_start_frequency'] = out['tx_ramp_rate'] / (4 * F_REF) + s_psf * (txpsf_code & 0x7FFF) * F_REF / 2 ** 14
    out['tx_pulse_length'] = be(46, 48) / F_REF
    out['pri'] = be(50, 52) / F_REF
    out['swst'] = be(53, 55) / F_REF
    out['swl'] = be(56, 58) / F_REF
    out['ssb_flag'] = h[:, 59] >> 7
    out['polarisation'] = (h[:, 59] >> 4) & 7
    out['elevation_beam'] = h[:, 60] >> 4
    out['azimuth_beam'] = ((h[:, 60] & 0xF) << 6) | (h[:, 61] >> 2)
    out['cal_mode'] = h[:, 62] >> 6
    out['tx_pulse_number'] = h[:, 62] & 0x1F
    out['signal_type'] = h[:, 63] >> 4
    out['swap'] = h[:, 63] & 1
    out['swath'] = h[:, 64]
    out['quads'] = be(65, 66)
    return out


def bursts(hdr):
    """The bursts of a measurement file's echo packets: runs of echo packets of one swath number whose PRI counts
    follow one another (a stripmap file is one run). -> list in time order of dict(swath (number), name ('IW2', or
    'S<n>' and '?<n>' for other numbers), index (the burst's place among its swath's bursts in the file), packets
    (indices into hdr of every echo packet of the run, including the first RANK, whose windows hold no echo of the
    burst's own pulses), echoes (packets[rank:], the packets whose data are echoes of the burst's pulses), rank,
    pri, n (echoes), t0, t1 (GPS seconds of the first and last echo packet), complete (False for a run with fewer
    packets than the swath's longest, such as a burst cut by the start or end of the file), aba (the azimuth beam
    addresses of the packets) and steering (fit_steering's dict))."""
    st = np.asarray(hdr['signal_type'])
    echo = np.nonzero(st == 0)[0]
    if echo.size == 0:
        return []
    sw, pc = np.asarray(hdr['swath'])[echo], np.asarray(hdr['pri_count'])[echo].astype(np.int64)
    brk = np.nonzero((np.diff(sw) != 0) | (np.diff(pc) != 1))[0] + 1
    out, count = [], {}
    for a, b in zip(np.r_[0, brk], np.r_[brk, len(echo)]):
        pk = echo[a:b]
        s = int(sw[a])
        k = count.get(s, 0)
        count[s] = k + 1
        rank = int(hdr['rank'][pk[0]])
        name = SWATH_NAMES.get(s, (f'S{s}' if 1 <= s <= 6 else f'?{s}'))
        out.append(dict(swath=s, name=name, index=k, packets=pk, echoes=pk[rank:], rank=rank, pri=float(hdr['pri'][pk[0]]),
                        n=max(0, len(pk) - rank), t0=float(hdr['time'][pk[0]]), t1=float(hdr['time'][pk[-1]]),
                        aba=np.asarray(hdr['azimuth_beam'])[pk]))
    longest = {}
    for b in out:
        longest[b['swath']] = max(longest.get(b['swath'], 0), len(b['packets']))
    for b in out:
        b['complete'] = len(b['packets']) == longest[b['swath']]
        b['steering'] = fit_steering(np.asarray(hdr['time'])[b['packets']], b['aba'])
    return out


def fit_steering(t, aba, tol=3.0):
    """The azimuth steering of a burst from its packets' times t [n] (GPS s) and azimuth beam addresses aba [n]: a
    straight line fitted to the times at which the address changes (each value's first packet), refitted without the
    values more than tol addresses off the first fit (the first packets of an IW3 burst carry addresses of another
    setting). -> dict(rate: rad/s (ABA_STEP times the addresses per second; 0 for a fixed beam), t_ref: the mean
    time of the changes, aba_ref: the fitted address at t_ref, residual: the largest misfit in addresses of the
    values kept, kept: the number of changes fitted)."""
    t = np.asarray(t, np.float64)
    a = np.asarray(aba, np.float64)
    ch = np.r_[0, np.nonzero(np.diff(a) != 0)[0] + 1]
    if len(ch) < 3:
        return dict(rate=0.0, t_ref=float(t.mean()), aba_ref=float(np.median(a)), residual=0.0, kept=len(ch))
    tc, ac = t[ch], a[ch]
    keep = np.ones(len(tc), bool)
    for _ in range(3):
        tm = tc[keep].mean()
        p = np.polyfit(tc[keep] - tm, ac[keep], 1)
        res = np.abs(ac - np.polyval(p, tc - tm))
        new = res <= tol
        if new.sum() < 3 or np.array_equal(new, keep):
            break
        keep = new
    tm = tc[keep].mean()
    p = np.polyfit(tc[keep] - tm, ac[keep], 1)
    return dict(rate=float(p[0] * ABA_STEP), t_ref=float(tm), aba_ref=float(p[1]),
                residual=float(np.abs(ac[keep] - np.polyval(p, tc[keep] - tm)).max()), kept=int(keep.sum()))


def doppler_centroid(z, prf, phase=None):
    """The Doppler centroid (Hz, within +-prf/2) of pulses z [P, n] (raw, range-compressed or frequency-domain
    samples, pulses in time order at the rate prf) by the phase of the average correlation of neighbouring pulses,
    after the pulses are multiplied by exp(-j phase) (phase [P], rad: a known Doppler history to remove, such as a
    TOPS burst's steering). -> (frequency, coherence of the correlation)."""
    z = np.asarray(z)
    if phase is not None:
        z = z * np.exp(-1j * np.asarray(phase, np.float64))[:, None].astype(np.complex64)
    c = np.sum(z[1:] * np.conj(z[:-1]))
    e = np.sqrt(np.sum(np.abs(z[1:]) ** 2) * np.sum(np.abs(z[:-1]) ** 2))
    return float(np.angle(c) * prf / (2 * np.pi)), float(np.abs(c) / e) if e > 0 else 0.0


def sampling_frequency(range_decimation):
    """Hz, after the decimation filter of the given code (Table 3.2-14: L / M times 4 f_ref)."""
    L, M = DECIMATION[int(range_decimation)]
    return L / M * 4.0 * F_REF


def orbit_from_packets(hdr):
    """The sub-commutated position, velocity and time words of the packets, assembled into state vectors:
    (times [n] GPS seconds, positions [n, 3] ECEF m, velocities [n, 3] m/s). A record is 22 words (indices 1 to
    22) spread over 22 consecutive packets; records that are incomplete or repeat the previous time are dropped."""
    idx, word = np.asarray(hdr['subcom_index']), np.asarray(hdr['subcom_word'])
    starts = np.nonzero(idx == 1)[0]
    recs = []
    for s in starts:
        if s + 22 > len(idx) or not np.array_equal(idx[s:s + 22], np.arange(1, 23)):
            continue
        w = word[s:s + 22].astype(np.uint64)
        raw = b''.join(int(x).to_bytes(2, 'big') for x in w)
        pos = np.frombuffer(raw[0:24], '>f8')
        vel = np.frombuffer(raw[24:36], '>f4').astype(np.float64)
        # Table 3.2-7: the 64-bit CUC stamp holds 8 unused bits, 32 bits of seconds and 24 bits of fraction
        secs = int.from_bytes(raw[37:41], 'big')
        frac = int.from_bytes(raw[41:44], 'big') / 2 ** 24
        recs.append((secs + frac, pos, vel))
    if not recs:
        raise ValueError('no complete position and velocity record in the sub-commutated ancillary data')
    recs.sort(key=lambda r: r[0])
    t = np.array([r[0] for r in recs])
    keep = np.r_[True, np.diff(t) > 1e-6]
    return t[keep], np.stack([r[1] for r in recs])[keep], np.stack([r[2] for r in recs])[keep]


def orbit_from_file(path):
    """The state vectors of an ESA Sentinel-1 orbit file (AUX_POEORB precise or AUX_RESORB restituted, the .EOF XML):
    (times [n] GPS seconds as the packets count them, positions [n, 3] ECEF m, velocities [n, 3] m/s). The file's
    TAI stamps less 19 s are GPS time; the packets' time base is 1980-01-06T00:00:00 GPS. On a 2014 stripmap
    datatake the packets' own records agree with the precise orbit to 1.4 m."""
    import re
    txt = open(path, 'rb').read().decode('utf-8', 'replace')
    recs = re.findall(r'<OSV>(.*?)</OSV>', txt, re.S)
    if not recs:
        raise ValueError(f'{path}: no <OSV> state vectors')
    def field(rec, tag):
        m = re.search(rf'<{tag}[^>]*>(.*?)</{tag}>', rec)
        if m is None:
            raise ValueError(f'{path}: state vector without <{tag}>')
        return m.group(1).split('=')[-1].strip()
    gps0 = np.datetime64('1980-01-06T00:00:00', 'ns')
    t = np.array([(np.datetime64(field(r, 'TAI'), 'ns') - gps0) / np.timedelta64(1, 's') for r in recs], np.float64) - 19.0
    pos = np.array([[float(field(r, k)) for k in ('X', 'Y', 'Z')] for r in recs])
    vel = np.array([[float(field(r, k)) for k in ('VX', 'VY', 'VZ')] for r in recs])
    order = np.argsort(t)
    return t[order], pos[order], vel[order]


def decode_user_data(data, hdr, sel):
    """The complex samples of the packets sel (indices into hdr): complex64 [len(sel), 2 max quads], shorter
    packets zero padded; and the number of packets whose bit stream ran out."""
    L = _decoder()
    buf = np.frombuffer(data, np.uint8)
    sel = np.asarray(sel)
    nq = hdr['quads'][sel]
    width = int(2 * nq.max())
    out = np.zeros((len(sel), width), np.complex64)
    bad = 0
    for i, p in enumerate(sel):
        o, n = int(hdr['user_offset'][p]), int(hdr['user_length'][p])
        q = int(nq[i])
        if q == 0 or n <= 0:
            continue
        chunk = np.ascontiguousarray(buf[o:o + n])
        row = np.zeros(2 * q, np.complex64)
        rc = L.decode_packet(chunk.ctypes.data, n, q, int(hdr['baq_mode'][p]), row.ctypes.data)
        bad += rc != 0
        out[i, :2 * q] = row
    return out, bad


def chirp(tx_start_frequency, tx_ramp_rate, tx_pulse_length, fs):
    """The baseband replica of the transmitted pulse at the sampling rate fs: exp(j 2 pi (f0 t + k t^2 / 2)) for
    0 <= t < TXPL."""
    L = int(round(tx_pulse_length * fs))
    t = np.arange(L) / fs
    return np.exp(2j * np.pi * (tx_start_frequency * t + 0.5 * tx_ramp_rate * t ** 2)).astype(np.complex64)


CAL_TYPES = {8: 'tx', 9: 'rx', 10: 'epdn', 11: 'ta', 12: 'apdn'}
# the peak delays the replica reconstruction combines, with their signs: Sentinel-1A and 1B tx + rx + ta - epdn - apdn;
# Sentinel-1C and 1D, which lack the ta and apdn pulses, tx + rx - epdn
# Two-way delay (s) added to every echo after the internal delay estimated from the calibration packets
# (io.read_sentinel1(range_calibration=True)): the mean slant-range offset of surveyed corner reflectors in
# FastSAR's images of three IW passes (S1A and S1D, IW1 to IW3, 2026), the modeled troposphere and a global
# ionosphere map's delay removed, was -0.49 m with a pass-to-pass spread of 0.1 m, the same for both missions
# within it. One value for every mission until passes of each say otherwise.
RANGE_CALIBRATION = {'default': 3.27e-9}

REPLICA_AB = {8: 1, 9: 1, 11: 1, 10: -1, 12: -1}
REPLICA_CD = {8: 1, 9: 1, 10: -1}


def internal_delay(data, hdr, echo_packet, max_packets=64, mission=None):
    """The instrument's internal time delay (s) estimated as ESA's processor does from the calibration packets (Level
    1 Detailed Algorithm Definition, 4.2.1.4): the correlation peak of each calibration pulse type with the nominal
    chirp, located to a fraction of a sample by a parabola, the median over the packets of a type, and the five
    types of the replica reconstruction combined as the replica is (tx, rx and ta less epdn and apdn; on Sentinel-1C
    and 1D (mission 'S1C' or 'S1D'), which have no ta and apdn pulses and use signal type 11 for the tx isolation
    pulse, tx and rx less epdn; the packet data start at the nominal transmit time, so the peak time is the delay). Only calibration packets with the pulse
    length of the given echo packet, or all of them when none has it (in IW the calibration pulses are those of the
    first subswath for every subswath), the tx type alone when the others are missing. -> (delay, packets used) or
    (None, 0)."""
    k = int(echo_packet)
    # the calibration pulses of the echoes' pulse length (their start frequency and ramp are those of the mode's first
    # sub-swath, so each packet's own values build its replica)
    combo = REPLICA_CD if str(mission).upper() in ('S1C', 'S1D') else REPLICA_AB
    cal = (hdr['error_flag'] == 0) & (hdr['baq_mode'] == 0) & (hdr['quads'] > 0) & np.isin(hdr['signal_type'], list(combo))
    same = cal & (np.abs(hdr['tx_pulse_length'] - hdr['tx_pulse_length'][k]) < 1e-9)
    if not same.any():
        same = cal
    peaks, used = {}, 0
    for st in combo:
        sel = np.nonzero(same & (hdr['signal_type'] == st))[0][:max_packets]
        if sel.size == 0:
            continue
        c = int(sel[0])
        fs = sampling_frequency(hdr['range_decimation'][c])
        rep = chirp(float(hdr['tx_start_frequency'][c]), float(hdr['tx_ramp_rate'][c]), float(hdr['tx_pulse_length'][c]), fs)
        z, _ = decode_user_data(data, hdr, sel)
        n, L = z.shape[1], len(rep)
        nfft = 1 << int(np.ceil(np.log2(n + L)))
        X = np.abs(np.fft.ifft(np.fft.fft(z, nfft, axis=1) * np.conj(np.fft.fft(rep, nfft))[None, :], axis=1)[:, :n])
        t = []
        for r in range(X.shape[0]):
            m = int(np.argmax(X[r]))
            if not 0 < m < n - 1 or X[r, m] < 20 * np.median(X[r]):
                continue
            a, b, c = X[r, m - 1], X[r, m], X[r, m + 1]
            d = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
            t.append((m + d) / fs)
        if t:
            peaks[st] = float(np.median(t))
            used += len(t)
    if all(st in peaks for st in combo):
        return sum(sign * peaks[st] for st, sign in combo.items()), used
    if 8 in peaks:
        return peaks[8], used
    return None, 0


# ESA's azimuth processing bandwidth of IW SLC products (Hz; the annotation's azimuthProcessing/processingBandwidth,
# IPF 3.x), the default band of tops_beam
IW_AZIMUTH_BANDWIDTH = {'IW1': 327.0, 'IW2': 313.0, 'IW3': 314.0}
# ESA's processing of IW and EW SLCs (the annotations of IPF 3.x products of 2026: processed azimuth band in Hz,
# azimuth and range Hamming coefficients), and the SLC grids (azimuth time interval, range sampling rate)
ESA_PROCESSING = {'IW1': (327.0, 0.70, 0.75), 'IW2': (313.0, 0.75, 0.75), 'IW3': (314.0, 0.75, 0.75),
                  'EW1': (233.0, 0.50, 0.60), 'EW2': (159.0, 0.75, 0.75), 'EW3': (156.0, 0.75, 0.75),
                  'EW4': (154.0, 0.75, 0.75), 'EW5': (159.0, 0.75, 0.75)}
AZIMUTH_BANDWIDTH = {k: v[0] for k, v in ESA_PROCESSING.items()}
SLC_GRID = {'IW': (2.0555563e-3, 12.0 / 7.0 * F_REF), 'EW': (2.919194958309765e-3, 2.0 / 3.0 * F_REF)}


def burst_id(t_mid, t_anx, relative_orbit, mode='IW'):
    """ESA's relative burst ID (Level 1 Detailed Algorithm Definition, 9.25): 1 + floor((dt - T_pre) / T_cycle) with
    dt = t_mid - t_anx + (relative_orbit - 1) T_orbit, t_mid the burst's mid sensing time and t_anx the ascending node
    time (both in seconds on one scale), T_orbit = 12 days / 175. The absolute ID takes the absolute orbit number in
    place of the relative one."""
    dt = float(t_mid) - float(t_anx) + (int(relative_orbit) - 1) * ORBIT_PERIOD
    return int(1 + np.floor((dt - BURST_ID_PRE[mode]) / BURST_CYCLE[mode]))


def tops_beam(meta, bandwidth=None, window=0.75, antenna_length=12.3, moving_receiver=True, doppler_shift=True):
    """fastsar.backproject's beam argument for a TOPS burst read by io.read_sentinel1(..., burst=k, meta=True): each
    pulse weighs a pixel by the pixel's place in the steered beam, the window spanning the band of look angles in
    which a target's Doppler sweeps `bandwidth` Hz (default ESA's processed band of the subswath,
    IW_AZIMUTH_BANDWIDTH) with a generalized Hamming window of coefficient `window` (ESA's 0.75; 1 a rectangle). The
    image then has the azimuth spectrum of ESA's frequency-domain processing of the burst: each target integrated
    over the pulses that see it inside that band, centered where the beam center crosses it. antenna_length (m): the
    weights are divided by the two-way azimuth pattern of a uniform aperture that long (Sentinel-1's antenna is 12.3
    m), as ESA's processor divides the band by its azimuth antenna pattern; None leaves the pattern in.
    moving_receiver: each pixel's receiver is taken where the platform is when that pixel's echo arrives (the reader
    takes it at the mid-swath delay, about 1.5 m of track from where it is for the near and far ends of an IW
    subswath). doppler_shift: each pulse's echo is read where its Doppler shift moves the compressed chirp, by
    -f_D c / (2 K_r) for Doppler f_D and chirp rate K_r (up to about 0.4 m at the ends of an IW burst; ESA's
    processor leaves it in its products)."""
    b = meta['beam']
    if bandwidth is None:
        if meta['burst']['name'] not in AZIMUTH_BANDWIDTH:
            raise ValueError(f"no default processed band for {meta['burst']['name']}: pass bandwidth= (Hz)")
        bandwidth = AZIMUTH_BANDWIDTH[meta['burst']['name']]
    c0, c1 = b['band']
    out = dict(d=b['d'], s=b['s'], width=(bandwidth * c0, bandwidth * c1), window=float(window),
               antenna=0.0 if not antenna_length else float(antenna_length) * F_CARRIER / 299792458.0)
    if moving_receiver and 'receive' in meta:
        out.update(rcv_vel=meta['receive']['vel'], rcv_delay=meta['receive']['delay'])
    if doppler_shift:
        # f_D = 2 |v| sin / lambda, so the envelope moves by -sin |v| f_c / K_r: m per unit of the look angle's sine
        out['range_shift'] = b['speed'] * F_CARRIER / float(meta['burst']['chirp_rate'])
    return out


def mosaic_beam(beam, tx, rcv=None):
    """The steered beam of tops_beam as NumPy functions for patches.form_mosaic: (u, w) with u(idx, points [m, 3]) ->
    [len(idx), m] the pixels' place in the band of each pulse idx (|u| <= 1/2 inside: form_mosaic's beam with
    umax=0.5) and w(idx, points) the weight backproject's beam applies (the window over the band, divided by the
    antenna pattern, zero outside), tx and rcv [P, 3] the transmit and receive positions in the points' frame."""
    d, s = np.asarray(beam['d'], np.float64), np.asarray(beam['s'], np.float64)
    w0, w1 = beam['width'] if np.ndim(beam['width']) else (beam['width'], 0.0)
    a, ant = float(beam.get('window', 1.0)), float(beam.get('antenna', 0.0) or 0.0)
    edge = float(beam.get('edge', 0.0) or 0.0)
    tx = np.asarray(tx, np.float64)
    rcv = None if rcv is None else np.asarray(rcv, np.float64)

    def geometry(idx, pts):
        pts = np.asarray(pts, np.float64)
        u1 = pts[None, :, :] - tx[idx][:, None, :]
        r1 = np.linalg.norm(u1, axis=-1)
        sn = (u1 * d[idx][:, None, :]).sum(-1) / r1
        R = r1
        if rcv is not None:
            u2 = pts[None, :, :] - rcv[idx][:, None, :]
            r2 = np.linalg.norm(u2, axis=-1)
            sn = 0.5 * (sn + (u2 * d[idx][:, None, :]).sum(-1) / r2)
            R = 0.5 * (r1 + r2)
        return sn - s[idx][:, None], R

    def u(idx, pts):
        ds, R = geometry(idx, pts)
        return ds / (w0 + w1 * R)

    def w(idx, pts):
        ds, R = geometry(idx, pts)
        x = ds / (w0 + w1 * R)
        if edge > 0:
            au = np.abs(x) - (0.5 - edge)
            out = np.where(np.abs(x) <= 0.5, np.where(au <= 0, 1.0, 0.5 * (1 + np.cos(np.pi * np.clip(au, 0, None) / edge))), 0.0)
        else:
            out = np.where(np.abs(x) <= 0.5, a + (1 - a) * np.cos(2 * np.pi * x), 0.0)
        if ant > 0:
            out = out / np.sinc(ant * ds) ** 2
        return out
    return u, w


def mosaic_track(meta, moving_receiver=True):
    """patches.form_mosaic's track for a burst read with meta=True: center [3] (local frame) -> equivalent monostatic
    phase centers [P, 3]: the point midway between each pulse's transmitter and its receiver (at the time the
    center's echo arrives with moving_receiver; the reader takes the receiver at the mid-swath delay, 1.5 m of track
    from where it is at either end of an IW subswath), moved along the line of sight so that its distance to the
    center is the mean of the two legs' (the bistatic range exceeds the midpoint's by b^2 / (8 R), 0.3 mm or 0.07 rad
    at C band for the 44 m between transmitter and receiver of an IW pulse)."""
    tx, rcv = np.asarray(meta['tx'], np.float64), np.asarray(meta['rcv'], np.float64)
    vel, rdel = np.asarray(meta['receive']['vel'], np.float64), np.asarray(meta['receive']['delay'], np.float64)

    def track(c):
        c = np.asarray(c, np.float64)
        r1 = np.linalg.norm(c - tx, axis=1)
        rx = rcv
        if moving_receiver:
            dtau = (r1 + np.linalg.norm(c - rcv, axis=1)) / 299792458.0 - rdel
            rx = rcv + vel * dtau[:, None]
        mid = 0.5 * (tx + rx)
        w = c - mid
        rm = np.linalg.norm(w, axis=1)
        delta = 0.5 * (r1 + np.linalg.norm(c - rx, axis=1)) - rm
        return mid - (delta / rm)[:, None] * w
    return track


def mosaic_range_shift(meta, beam):
    """patches.form_mosaic's range_shift for tops_beam's beam: center [3] -> the shift of the echoes' envelope (m) at
    the center's band center (range_shift times the sine of the look angle where the steered beam crosses it), or 0
    where the burst's beam does not cross it."""
    if beam.get('range_shift') is None:
        return None
    u, _ = mosaic_beam(beam, meta['tx'], meta['rcv'])
    tx, d = np.asarray(meta['tx'], np.float64), np.asarray(beam['d'], np.float64)
    k = np.broadcast_to(np.asarray(beam['range_shift'], np.float64), (len(tx),))

    def shift(c):
        c = np.asarray(c, np.float64)
        g = u(slice(None), c[None])[:, 0]
        i = np.nonzero(np.diff(np.sign(g)))[0]
        if len(i) == 0:
            return 0.0
        i = int(i[0])
        f = g[i] / (g[i] - g[i + 1])
        w = c - tx[i:i + 2]
        sn = (w * d[i:i + 2]).sum(1) / np.linalg.norm(w, axis=1)
        return float((k[i] * sn[0]) * (1 - f) + (k[i + 1] * sn[1]) * f)
    return shift


def _aux_xml(path, kind):
    """The XML text of an ESA auxiliary product (a .SAFE directory, its zip, or the XML file); kind 'cal' or 'ins'."""
    import os
    import zipfile
    s = str(path)
    if s.lower().endswith('.zip'):
        with zipfile.ZipFile(s) as z:
            n = [x for x in z.namelist() if x.endswith('.xml') and f'aux-{kind}' in os.path.basename(x)]
            return z.read(n[0]).decode('utf-8', 'replace')
    if os.path.isdir(s):
        import glob
        n = glob.glob(os.path.join(s, 'data', f'*aux-{kind}*.xml'))
        return open(n[0], encoding='utf-8', errors='replace').read()
    return open(s, encoding='utf-8', errors='replace').read()


def read_aux_cal(path):
    """The elevation antenna patterns of an ESA AUX_CAL product: dict {(swath, polarisation): (angles [n] deg about
    the antenna's boresight, complex values [n])}, as ESA's processor reads them (Level 1 Detailed Algorithm
    Definition, 9.5: the pattern at the elevation angle less the roll)."""
    import xml.etree.ElementTree as ET
    r = ET.fromstring(_aux_xml(path, 'cal'))
    out = {}
    for c in r.iter('calibrationParams'):
        e = c.find('elevationAntennaPattern')
        if e is None:
            continue
        v = np.array(e.find('values').text.split(), np.float64)
        v = v[0::2] + 1j * v[1::2]
        inc = float(e.find('elevationAngleIncrement').text)
        out[(c.find('swath').text, c.find('polarisation').text)] = ((np.arange(len(v)) - (len(v) - 1) / 2) * inc, v)
    return out


def read_aux_ins(path):
    """Parameters of an ESA AUX_INS product: dict(roll=(reference angle deg, reference height m, sensitivity deg/m),
    swst_bias s, azimuth_time_bias s, radar_frequency Hz, delta_tx_latch s, delta_t_suppr s). The antenna's roll
    at platform height h is reference angle - sensitivity (h - reference height)."""
    import re
    t = _aux_xml(path, 'ins')
    g = lambda tag: float(re.search(rf'<{tag}>([^<]+)<', t).group(1))
    return dict(roll=(g('referenceAntennaAngle'), g('referenceHeight'), g('rollSteeringSensitivity')), swst_bias=g('swstBias'),
                azimuth_time_bias=g('azimuthTimeBias'), radar_frequency=g('radarFrequency'), delta_tx_latch=g('deltaTXLatch'),
                delta_t_suppr=g('deltaTSuppr'))


def range_gain(meta, points, aux_cal, aux_ins, polarisation, reference_range=800e3, spreading=True):
    """ESA's range-dependent gain correction at points [..., 3] (local frame) of a burst (Level 1 Detailed Algorithm
    Definition, 6.1.2, 9.5, 9.6): the reciprocal of the complex elevation antenna pattern with the square root taken
    of its modulus only, the pattern (aux_cal: read_aux_cal's dict or a path) at the look angle from nadir at the
    burst's middle pulse less the roll (aux_ins: read_aux_ins's dict or a path; the roll from the platform's height),
    and with spreading the range spreading loss (R / reference_range)^(3/2) in amplitude. -> complex [...]."""
    from .io import local_to_ecf, ecf_to_geodetic
    cal = read_aux_cal(aux_cal) if not isinstance(aux_cal, dict) else aux_cal
    ins = read_aux_ins(aux_ins) if not isinstance(aux_ins, dict) else aux_ins
    key = (meta['burst']['name'], str(polarisation).upper())
    if key not in cal:
        raise ValueError(f'the AUX_CAL product has no elevation pattern for {key}')
    ang, val = cal[key]
    P = len(meta['tx'])
    a = local_to_ecf(0.5 * (np.asarray(meta['tx'][P // 2]) + np.asarray(meta['rcv'][P // 2])), meta)
    lat, lon, h = ecf_to_geodetic(a)
    ref, href, sens = ins['roll']
    roll = ref - sens * (h - href)
    la, lo = np.radians(lat), np.radians(lon)
    up = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    X = local_to_ecf(np.asarray(points, np.float64), meta)
    w = X - a
    R = np.linalg.norm(w, axis=-1)
    look = np.degrees(np.arccos(np.clip(-(w @ up) / R, -1, 1)))
    gpat = np.interp(look - roll, ang, val.real) + 1j * np.interp(look - roll, ang, val.imag)
    corr = np.exp(-1j * np.angle(gpat)) / np.sqrt(np.abs(gpat))
    if spreading:
        corr = corr * (R / reference_range) ** 1.5
    return corr
