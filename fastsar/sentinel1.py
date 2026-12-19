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
from . import _warnings

__all__ = ['tops_beam', 'burst_id', 'orbit_from_file', 'read_aux_cal', 'read_aux_cal_azimuth', 'read_aux_pp1',
           'read_aux_ins', 'beta_constant', 'beam_gain', 'elevation_nadir', 'element_gain', 'range_gain',
           'receiver_gain', 'echo_delay_correction', 'replica_delay', 'fit_steering', 'doppler_centroid',
           'sampling_frequency', 'chirp', 'BETA_CALIBRATION', 'ESA_PROCESSING', 'DN_SCALE']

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
// table-driven decoder: the next bits of the stream as one integer, one lookup per sample
struct Reader { const uint8_t* p; long nbits; long pos; bool bad;
  Reader(const uint8_t* p_, long n_) : p(p_), nbits(8 * n_), pos(0), bad(false) {}
  // the k <= 24 bits at pos, zeros past the end
  inline uint32_t peek(int k) const {
    long by = pos >> 3; uint64_t v = 0;
    if (pos + 64 <= nbits) { memcpy(&v, p + by, 8); v = __builtin_bswap64(v); }
    else { long left = (nbits >> 3) - by; for (long i = 0; i < 8; ++i) v = (v << 8) | (i < left ? p[by + i] : 0); }
    return (uint32_t)((v << (pos & 7)) >> (64 - k));
  }
  // k bits read as the bit-by-bit reader reads them: missing bits are zeros, the position stops at the end
  inline uint32_t take(int k) { uint32_t v = peek(k); if (pos + k > nbits) { bad = true; pos = nbits; } else pos += k; return v; }
  inline void align16() { pos = (pos + 15) & ~15L; }
};
static const char* codes[5][16] = {
  {"0", "10", "110", "111"},
  {"0", "10", "110", "1110", "1111"},
  {"0", "10", "110", "1110", "11110", "111110", "111111"},
  {"00", "01", "10", "110", "1110", "11110", "111110", "1111110", "11111110", "11111111"},
  {"00", "010", "011", "100", "101", "1100", "1101", "1110", "11110", "111110", "11111100", "11111101", "111111100", "111111101", "111111110", "111111111"}};
static const int ncodes[5] = {4, 5, 7, 10, 16};
// tab[brc][the next 10 bits: sign, then the code] = length of sign and code (bits) << 8 | sign << 4 | magnitude code
static uint16_t tab[5][1024]; static int built = 0;
static void build() {
  if (built) return;
  for (int t = 0; t < 5; ++t)
    for (int m = 0; m < ncodes[t]; ++m) {
      int len = (int)strlen(codes[t][m]); unsigned c = 0;
      for (int i = 0; i < len; ++i) c = (c << 1) | (unsigned)(codes[t][m][i] - '0');
      for (unsigned s = 0; s < 2; ++s)
        for (unsigned rest = 0; rest < (1u << (9 - len)); ++rest)
          tab[t][(s << 9) | (c << (9 - len)) | rest] = (uint16_t)(((len + 1) << 8) | (s << 4) | m);
    }
  built = 1;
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
  Reader r(p, n);
  int nb = (nq + 127) / 128;
  if (nb > 512 || nq > 65536) return 2;
  int brc[512]; int thidx[512];
  // first pass: sign << 4 | magnitude code of every sample per channel (0 IE, 1 IO, 2 QE, 3 QO), or the 10-bit
  // word of a bypass sample; the threshold index of a block is only known after the QE channel, so values are
  // reconstructed afterwards
  static thread_local uint16_t sm[4][65536];
  const bool fd = baqmod >= 12, bq = baqmod >= 3 && baqmod <= 5;
  for (int ch = 0; ch < 4; ++ch) {
    int k = 0;
    for (int b = 0; b < nb; ++b) {
      int cnt = (b == nb - 1) ? (nq - 128 * b) : 128;
      if (fd) {
        if (ch == 0) { brc[b] = (int)r.take(3); if (brc[b] > 4) { r.bad = true; brc[b] = 0; } }
        if (ch == 2) thidx[b] = (int)r.take(8);
        const uint16_t* T = tab[brc[b]];
        int i = 0;
        // whole codes are in the stream while 10 bits remain: no end checks
        for (; i < cnt && r.pos + 10 * (long)(cnt - i) <= r.nbits; ++i) { uint16_t e = T[r.peek(10)]; r.pos += e >> 8; sm[ch][k++] = e & 0xFF; }
        for (; i < cnt; ++i) {
          uint16_t e = T[r.peek(10)]; int len = e >> 8;
          if (r.pos + len > r.nbits) {
            // the stream ends inside this sample. As a reader of single bits has it: the sign if it is there, and
            // the code that one zero bit after the last real one completes, or code 0
            long avail = r.nbits - r.pos - 1;                // real bits of the code
            unsigned s = avail >= 0 ? ((e >> 4) & 1) : 0;
            unsigned m = (avail >= 0 && len - 1 - avail == 1) ? (e & 15) : 0;
            sm[ch][k++] = (uint16_t)((s << 4) | m); r.bad = true; r.pos = r.nbits;
          } else { r.pos += len; sm[ch][k++] = e & 0xFF; }
        }
      } else if (bq) {
        if (ch == 2) thidx[b] = (int)r.take(8);
        for (int i = 0; i < cnt; ++i) { uint32_t v = r.take(baqmod); sm[ch][k++] = (uint16_t)(((v >> (baqmod - 1)) << 4) | (v & ((1u << (baqmod - 1)) - 1))); }
      } else {
        for (int i = 0; i < cnt; ++i) sm[ch][k++] = (uint16_t)r.take(10);
      }
    }
    r.align16();
  }
  // second pass: a table of the 32 values of each block (sign, magnitude code)
  float lut[32];
  for (int b = 0; b < nb; ++b) {
    int i0 = 128 * b, i1 = (b == nb - 1) ? nq : i0 + 128;
    if (fd) for (int c = 0; c < 32; ++c) lut[c] = (c & 15) < ncodes[brc[b]] ? (float)recon_fdbaq(brc[b], thidx[b], c >> 4, c & 15) : 0.0f;
    else if (bq) for (int c = 0; c < 32; ++c) lut[c] = (c & 15) < (1 << (baqmod - 1)) ? (float)recon_baq(baqmod, thidx[b], c >> 4, c & 15) : 0.0f;
    for (int ch = 0; ch < 4; ++ch) {
      // even sample i: IE (ch 0) real, QE (ch 2) imaginary; odd sample i: IO (ch 1) real, QO (ch 3) imaginary
      float* o = out + ((ch & 1) ? 2 : 0) + (ch >> 1);
      const uint16_t* s = sm[ch];
      if (fd || bq) for (int i = i0; i < i1; ++i) o[4 * i] = lut[s[i]];
      else for (int i = i0; i < i1; ++i) { int m = s[i] & 511; o[4 * i] = (s[i] >> 9) ? -(float)m : (float)m; }
    }
  }
  return r.bad ? 1 : 0;
}
// packets [count] of one file: user data at buf + off[k] of len[k] bytes, nq[k] quads, baq mode baq[k]; the samples
// of packet k to out + k * stride floats (2 * 2 nq[k] of them; the rest of the row is left as it is); returns the
// number of packets whose bit stream ran out
extern "C" int decode_packets(const uint8_t* buf, const int64_t* off, const int64_t* len, const int32_t* nq, const int32_t* baq,
                              int count, long stride, float* out) {
  build();
  int bad = 0;
  for (int k = 0; k < count; ++k)
    if (nq[k] > 0 && len[k] > 0) bad += decode_packet(buf + off[k], (long)len[k], nq[k], baq[k], out + (long)k * stride) != 0;
  return bad;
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
        L.decode_packets.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int, ctypes.c_long, ctypes.c_void_p]
        L.decode_packets.restype = ctypes.c_int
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


def attitude_from_packets(hdr):
    """The sub-commutated attitude words of the packets (indices 23 to 42 of each 64-packet cycle): (times [n] GPS
    seconds, quaternions [n, 4] scalar first, angular rates [n, 3] rad/s). The quaternion's rotation matrix has the
    satellite's body axes as columns in the inertial frame of J2000 (body_axes takes them to the Earth-fixed frame):
    x along the Earth-fixed velocity (the zero-Doppler steering), z the antenna's mechanical boresight, about 30
    degrees from nadir to the right. Empty arrays when the file holds no complete record."""
    idx, word = np.asarray(hdr['subcom_index']), np.asarray(hdr['subcom_word'])
    recs = []
    for s in np.nonzero(idx == 23)[0]:
        if s + 20 > len(idx) or not np.array_equal(idx[s:s + 20], np.arange(23, 43)):
            continue
        raw = b''.join(int(x).to_bytes(2, 'big') for x in word[s:s + 20].astype(np.uint64))
        q = np.frombuffer(raw[0:16], '>f4').astype(np.float64)
        if not np.isfinite(q).all() or abs(np.linalg.norm(q) - 1.0) > 1e-3:
            continue
        recs.append((int.from_bytes(raw[29:33], 'big') + int.from_bytes(raw[33:36], 'big') / 2 ** 24, q,
                     np.frombuffer(raw[16:28], '>f4').astype(np.float64)))
    if not recs:
        return np.zeros(0), np.zeros((0, 4)), np.zeros((0, 3))
    recs.sort(key=lambda r: r[0])
    t = np.array([r[0] for r in recs])
    keep = np.r_[True, np.diff(t) > 1e-6]
    return t[keep], np.stack([r[1] for r in recs])[keep], np.stack([r[2] for r in recs])[keep]


def eci_to_ecef(t_gps):
    """The rotation matrix from the inertial frame of J2000 to the Earth-fixed frame at a GPS time (s): precession
    (IAU 1976), nutation (the four largest terms of IAU 1980, half an arc second), Greenwich apparent sidereal time
    with UT1 taken as UTC (under a second: 15 arc seconds about the pole at most), no polar motion."""
    def r1(a):
        c, s_ = np.cos(a), np.sin(a)
        return np.array([[1, 0, 0], [0, c, s_], [0, -s_, c]])

    def r2(a):
        c, s_ = np.cos(a), np.sin(a)
        return np.array([[c, 0, -s_], [0, 1, 0], [s_, 0, c]])

    def r3(a):
        c, s_ = np.cos(a), np.sin(a)
        return np.array([[c, s_, 0], [-s_, c, 0], [0, 0, 1]])
    asec = np.radians(1.0 / 3600.0)
    leap = 16.0 if t_gps < 1119744016 else 17.0 if t_gps < 1167264017 else 18.0
    jd = 2444244.5 + (float(t_gps) - leap) / 86400.0                      # UTC
    T = (jd + (leap + 51.184) / 86400.0 - 2451545.0) / 36525.0            # centuries of terrestrial time
    zeta = (2306.2181 * T + 0.30188 * T ** 2 + 0.017998 * T ** 3) * asec
    z = (2306.2181 * T + 1.09468 * T ** 2 + 0.018203 * T ** 3) * asec
    th = (2004.3109 * T - 0.42665 * T ** 2 - 0.041833 * T ** 3) * asec
    om, sun, moon = (np.radians(v) for v in (125.04452 - 1934.136261 * T, 280.4665 + 36000.7698 * T, 218.3165 + 481267.8813 * T))
    dpsi = (-17.20 * np.sin(om) - 1.32 * np.sin(2 * sun) - 0.23 * np.sin(2 * moon) + 0.21 * np.sin(2 * om)) * asec
    deps = (9.20 * np.cos(om) + 0.57 * np.cos(2 * sun) + 0.10 * np.cos(2 * moon) - 0.09 * np.cos(2 * om)) * asec
    eps = (84381.448 - 46.8150 * T - 0.00059 * T ** 2 + 0.001813 * T ** 3) * asec
    Tu = (jd - 2451545.0) / 36525.0
    gmst = (67310.54841 + (876600.0 * 3600.0 + 8640184.812866) * Tu + 0.093104 * Tu ** 2 - 6.2e-6 * Tu ** 3) % 86400.0
    gast = np.radians(gmst / 240.0) + dpsi * np.cos(eps)
    return r3(gast) @ r1(-(eps + deps)) @ r3(-dpsi) @ r1(eps) @ r3(-z) @ r2(th) @ r3(-zeta)


def body_axes(t_gps, q):
    """The satellite's body axes in the Earth-fixed frame (columns x, y, z) from an attitude quaternion of the
    packets (attitude_from_packets) at its GPS time."""
    w, x, y, z = np.asarray(q, np.float64) / np.linalg.norm(q)
    m = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return eci_to_ecef(t_gps) @ m


def measured_roll(attitude, orbit, t):
    """The antenna's roll (degrees) at GPS time t from the packets' attitude: the angle of the geodetic nadir from
    the body's z axis about its x axis, as ESA's annotations give it (within 0.002 degrees on five datatakes of three
    missions), linear between the two records about t. attitude: (times, quaternions) of attitude_from_packets;
    orbit: (times, positions, velocities). None when no record lies within 3 s."""
    from .raw import hermite_orbit
    from .io import ecf_to_geodetic
    ta, qa = np.asarray(attitude[0], np.float64), np.asarray(attitude[1], np.float64)
    if len(ta) == 0 or np.min(np.abs(ta - t)) > 3.0:
        return None
    orb = hermite_orbit(*orbit)
    k = int(np.clip(np.searchsorted(ta, t), 1, len(ta) - 1)) if len(ta) > 1 else 0
    out = []
    for j in ((k - 1, k) if len(ta) > 1 else (0,)):
        lat, lon, _ = ecf_to_geodetic(orb(np.array([ta[j]]))[0][0])
        la, lo = np.radians(lat), np.radians(lon)
        nad = -np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]) @ body_axes(ta[j], qa[j])
        out.append(np.degrees(np.arctan2(-nad[1], nad[2])))
    if len(out) == 1:
        return float(out[0])
    return float(out[0] + (out[1] - out[0]) * (t - ta[k - 1]) / (ta[k] - ta[k - 1]))


def orbit_from_file(path):
    """The state vectors of an ESA Sentinel-1 orbit file (AUX_POEORB precise or AUX_RESORB restituted, the .EOF XML):
    (times [n] GPS seconds as the packets count them, positions [n, 3] ECEF m, velocities [n, 3] m/s). The file's
    TAI stamps less 19 s are GPS time; the packets' time base is 1980-01-06T00:00:00 GPS. On a 2014 stripmap
    datatake the packets' own records agree with the precise orbit to 1.45 m rms (2.46 m at most)."""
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
    packets zero padded; and the number of packets whose bit stream ran out (or held an invalid bit rate code:
    their samples are not to be used). One call into the decoder for all the packets; it holds no lock, so blocks
    of packets decode side by side on threads."""
    L = _decoder()
    buf = np.frombuffer(data, np.uint8)
    sel = np.asarray(sel)
    nq = np.ascontiguousarray(hdr['quads'][sel], np.int32)
    width = int(2 * nq.max()) if len(sel) else 0
    out = np.zeros((len(sel), width), np.complex64)
    if not len(sel) or not width:
        return out, 0
    off = np.ascontiguousarray(hdr['user_offset'][sel], np.int64)
    ln = np.ascontiguousarray(hdr['user_length'][sel], np.int64)
    if (off < 0).any() or (off + np.maximum(ln, 0) > len(buf)).any():
        raise ValueError('packet user data beyond the end of the file')
    baq = np.ascontiguousarray(hdr['baq_mode'][sel], np.int32)
    bad = L.decode_packets(buf.ctypes.data, off.ctypes.data, ln.ctypes.data, nq.ctypes.data, baq.ctypes.data, len(sel), 2 * width,
                           out.ctypes.data)
    return out, int(bad)


def chirp(tx_start_frequency, tx_ramp_rate, tx_pulse_length, fs):
    """The baseband replica of the transmitted pulse at the sampling rate fs: exp(j 2 pi (f0 t + k t^2 / 2)) for
    0 <= t < TXPL."""
    L = int(round(tx_pulse_length * fs))
    t = np.arange(L) / fs
    return np.exp(2j * np.pi * (tx_start_frequency * t + 0.5 * tx_ramp_rate * t ** 2)).astype(np.complex64)


CAL_TYPES = {8: 'tx', 9: 'rx', 10: 'epdn', 11: 'ta', 12: 'apdn'}
# ESA's SWST bias of each mission (s; AUX_INS swstBias of the mission's current product: S1A V20250601 G20251015, S1C
# V20250224 G20251015 and G20260604, S1D V20260319 G20260415 and G20260603; S1C's first AUX_INS, G20250324, carried
# S1A's value). ESA's SLCs place an echo at the delay the packets give less the replica's internal delay
# (internal_delay) less this bias: on three IW reflector passes of 2026 FastSAR with both and without the chirp's
# Doppler range shift lies where ESA's SLCs do to 0.013 m, and on IW1 bursts the coherence with ESA's SLC peaks
# where FastSAR's delay is ESA's plus this bias to 0.1 ns (three S1A collections, one S1D) and 0.4 ns (one S1C).
SWST_BIAS = {'S1A': -8.2256909e-9, 'S1C': -5.9341056e-9, 'S1D': -6.4576909e-9}
# Two-way delay (s) added to every echo after the internal delay and the SWST bias (io.read_sentinel1(
# range_calibration=True)): the mean slant-range offset of surveyed corner reflectors in FastSAR's images of three IW
# passes (S1A and S1D, IW1 to IW3, 2026), the modeled troposphere and a global ionosphere map's delay removed, was
# +0.145 m with a pass-to-pass spread of 0.18 m (ESA's SLCs +0.095 m). One value for every mission.
RANGE_CALIBRATION = {'default': -0.97e-9}


def echo_delay_correction(mission):
    """The two-way delay (s) io.read_sentinel1 adds to the echoes' delays in IW and EW bursts after removing the
    internal delay estimated from the calibration packets: less the mission's SWST bias (SWST_BIAS; none for a
    mission without one) plus RANGE_CALIBRATION."""
    m = str(mission).upper()
    return -SWST_BIAS.get(m, 0.0) + RANGE_CALIBRATION.get(m, RANGE_CALIBRATION['default'])
# The constant of tops.radiometry that takes FastSAR's normalized images to beta nought as ESA's SLCs and their
# calibration annotations give it (|DN|^2 / betaNought^2), in dB of power, per mission and mode. Found on development
# bursts against ESA's SLCs of the same datatakes (2026; one burst per subswath; the receiver's gain variation, the
# element pattern, ESA's elevation angles and ESA's gain of each beam relative to its mode applied, beam_gain): the
# bursts of a datatake then give the same constant to 0.04 to 0.16 dB.
#   S1A IW 185.25 (IW1 to IW3 VV; AUX_CAL V20190228 G20240327, AUX_PP1 V20190228 G20250515)
#   S1A EW 184.41 (EW1 to EW5 VV over the Amazon rain forest, the same files)
#   S1D IW 203.72 (IW1 to IW3 VV of two datatakes, 203.66 and 203.74; AUX_CAL V20260715 G20260805)
#   S1C IW 203.64 (IW1 to IW3 VV; AUX_CAL V20250427 G20260604), S1C EW 202.55 (EW1 to EW5 HH, the same files)
#   S1D EW 202.63 (EW1 to EW5 HH)
# It carries the absolute level of the mission's AUX_CAL patterns and what ESA's processor takes from the internal
# calibration's power-gain product, and it does not follow the instrument's drift. A mission's two modes differ:
# EW is 1.09 dB below IW on Sentinel-1C and on Sentinel-1D (the second was predicted from the first before it was
# measured, and came out within 0.01 dB) and 0.84 dB below on Sentinel-1A (predicted the same way, 0.25 dB off). A
# mode without its own entry takes the other mode's with EW_OVER_IW, and the notes say so. Other missions: 1
# (relative radiometry only).
BETA_CALIBRATION = {('S1A', 'IW'): 185.25, ('S1A', 'EW'): 184.41, ('S1C', 'IW'): 203.64, ('S1C', 'EW'): 202.55,
                    ('S1D', 'IW'): 203.72, ('S1D', 'EW'): 202.63}
EW_OVER_IW = -1.09              # dB: the constant of EW less that of IW on Sentinel-1C and 1D (-0.84 on Sentinel-1A)
# Hz, the PRF of each swath (the packets' PRI; the same on Sentinel-1A, 1C and 1D)
SWATH_PRF = {'IW1': 1717.129, 'IW2': 1451.627, 'IW3': 1685.817, 'EW1': 1647.922, 'EW2': 1939.278, 'EW3': 1647.777, 'EW4': 1897.898,
             'EW5': 1630.668}


def beta_constant(mission, mode):
    """The beta nought constant (an amplitude factor) of a mission ('S1A', ...) and mode ('IW' or 'EW'), and where it
    comes from: 'S1C EW'; for a mission with one mode's constant only, that one with EW_OVER_IW and a source that
    says so; or None with the factor 1 for a mission without one."""
    mission, mode = str(mission).upper(), str(mode).upper()
    if (mission, mode) in BETA_CALIBRATION:
        return 10.0 ** (BETA_CALIBRATION[(mission, mode)] / 20.0), f'{mission} {mode}'
    other = {'IW': 'EW', 'EW': 'IW'}.get(mode)
    if (mission, other) in BETA_CALIBRATION:
        db = BETA_CALIBRATION[(mission, other)] + (EW_OVER_IW if mode == 'EW' else -EW_OVER_IW)
        return (10.0 ** (db / 20.0),
                f'{mission} {other} with the difference between modes of Sentinel-1C and 1D (not checked on {mission})')
    return 1.0, None


def beam_gain(aux_pp1, swath, polarisation):
    """ESA's calibration of a beam relative to its mode (an amplitude factor): the processor's gain of the swath and
    polarisation (aux_pp1: read_aux_pp1's dict) over the square root of the swath's PRF, over the geometric mean of
    the same over the mode's swaths and the two like polarisations. The gain's square holds the PRF, since ESA's
    azimuth compression is normalized per pulse, and a level of the mode that is not ours to take (the gains of EW
    sit 2 to 3 dB above those of IW after the PRF on every mission); what is left is the beam's and the
    polarisation's own calibration, up to 0.5 dB."""
    g = aux_pp1['gain']
    if swath not in SWATH_PRF:
        raise ValueError(f'beam_gain is for the IW and EW swaths, not {swath!r}')
    if (swath, polarisation) not in g:
        raise ValueError(f'the AUX_PP1 product has no gain for {(swath, polarisation)}')
    rel = lambda s_, p_: g[(s_, p_)] / np.sqrt(SWATH_PRF[s_])
    ref = [np.log(rel(s_, p_)) for s_ in SWATH_PRF if s_[:2] == swath[:2] for p_ in ('HH', 'VV') if (s_, p_) in g]
    return float(rel(swath, polarisation) / np.exp(np.mean(ref))) if ref else 1.0


# The nadir from which the elevation angle into AUX_CAL's patterns is counted where no AUX_PP1 says (its
# geodeticElevationAnglesFlag): each mission's convention, from the Earth's center on Sentinel-1A and 1B (their
# AUX_PP1 say false), along the ellipsoid's normal on Sentinel-1C and 1D (theirs say true). The roll is the geodetic
# one for all, so the geodetic angle is the antenna's own; the geocentric one is 0.036 degrees less at 34 degrees of
# latitude, 0.046 at 65 and 0.05 at 77 (0.1 to 0.2 dB at a subswath's edges). ESA's processor counted the angle from
# the Earth's center for every mission until IPF 003.92 (May 2025), which brought the flag: Sentinel-1C's AUX_PP1
# files from before it have none, and its products of early 2025 have every EW subswath seam stepping up by 0.3 to
# 0.5 dB at 65 degrees of latitude. A file without the flag takes the mission's convention here.
ELEVATION_NADIR = {'S1A': 'geocentric', 'S1B': 'geocentric'}


def elevation_nadir(mission, aux_pp1=None, mode='IW'):
    """Where the elevation angle into AUX_CAL's patterns is counted from, 'geodetic' or 'geocentric', for a
    mission ('S1A', ...) and mode ('IW' or 'EW'): AUX_PP1's flag for the mode (aux_pp1: read_aux_pp1's dict) where the
    file has one, else the mission's convention (ELEVATION_NADIR; 'geodetic' for a mission it does not name)."""
    flag = None if aux_pp1 is None else aux_pp1.get('geodetic', {}).get(str(mode).upper()[:2])
    if flag is not None:
        return 'geodetic' if flag else 'geocentric'
    return ELEVATION_NADIR.get(str(mission or '').upper(), 'geodetic')


# The length (m) along the track of the antenna's elements, the tiles whose own pattern a steered beam keeps: the
# uniform aperture whose two-way pattern fits AUX_CAL's azimuthAntennaElementPattern (0.82 to 0.87 m over the
# subswaths of three missions; -0.7 dB at the 0.6 degrees an IW1 burst steers to)
ELEMENT_LENGTH = 0.85


def element_gain(psi, pattern=None):
    """The two-way power pattern of the antenna's elements at the angle psi (rad) a beam is steered to from
    broadside, 1 at broadside: what a TOPS burst loses toward its ends (scalloping). pattern: AUX_CAL's (angles deg,
    two-way power dB), read_aux_cal_azimuth's 'element'; default a uniform element of ELEMENT_LENGTH."""
    psi = np.asarray(psi, np.float64)
    if pattern is None:
        return np.sinc(ELEMENT_LENGTH * F_CARRIER / C * np.sin(psi)) ** 4
    ang, db = pattern
    return 10.0 ** ((np.interp(np.degrees(psi), ang, db) - np.max(db)) / 10.0)
# ESA's SLC digital numbers: |DN|^2 = beta nought times this squared (the calibration annotation's dn vector; its
# betaNought vector is this times the square root of the mission's absoluteCalibrationConstant)
DN_SCALE = {'IW': 237.0, 'EW': 543.0}

REPLICA_AB = {8: 1, 9: 1, 11: 1, 10: -1, 12: -1}
REPLICA_CD = {8: 1, 9: 1, 10: -1}


def replica_delay(pulses, combo, nominal, fs, up=8):
    """The internal time delay (s) of a reconstructed replica: pulses {signal type: complex samples} the calibration
    pulses of each type (each averaged over its packets, the data starting at the nominal transmit time), combo {signal
    type: +1 or -1} how the replica combines them (REPLICA_AB or REPLICA_CD), nominal the nominal chirp at the
    sampling rate fs. The spectra are multiplied and divided as the signs say over the nominal chirp's band, which
    leaves the chirp once through the composite path, and the delay is the peak of that replica's correlation with
    the nominal chirp (the magnitude upsampled `up` times, a parabola through the peak). This is the order of the
    Level 1 Detailed Algorithm Definition (reconstruct, then correlate), and on 16 Sentinel-1A, 1C and 1D products
    (IW and EW) it gives ESA's annotated delay to 0.06 ns. The earlier estimate, a sum of each type's own peak placed
    by a parabola through three samples 8.9 ns apart, was off by -3.5 to +3.9 ns from product to product: on these
    tilted, dispersed pulses such a parabola is biased by up to 1.5 ns by where the peak falls between samples, and
    the five types' biases add with their signs (a sum of each type's own peak equals the replica's only when the
    paths are pure delays; on Sentinel-1's pulses, upsampled, it comes within 0.06 ns too)."""
    n = min(len(p) for p in pulses.values())
    nfft = 1 << int(np.ceil(np.log2(n + len(nominal))))
    C_ = np.fft.fft(np.asarray(nominal, np.complex128), nfft)
    mag = np.abs(C_)
    band = mag > 0.5 * np.median(mag[mag > 0.1 * mag.max()])
    R = np.ones(nfft, np.complex128)
    for st, sign in combo.items():
        F = np.fft.fft(np.asarray(pulses[st][:n], np.complex128), nfft)
        R = R * (F if sign > 0 else 1.0 / np.where(band & (F != 0), F, 1.0))
    X = np.where(band, R, 0) * np.conj(C_)
    Y = np.zeros(nfft * up, np.complex128)
    h = nfft // 2
    Y[:h], Y[-h:] = X[:h], X[-h:]
    x = np.abs(np.fft.ifft(Y))[:n * up]
    m = int(np.argmax(x))
    if not 0 < m < len(x) - 1:
        return float(m / (fs * up))
    a, b, c = x[m - 1], x[m], x[m + 1]
    d = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
    return float((m + d) / (fs * up))


def internal_delay(data, hdr, echo_packet, max_packets=64, mission=None):
    """The instrument's internal time delay (s) estimated as ESA's processor does from the calibration packets (Level
    1 Detailed Algorithm Definition, 4.2.1.4): the pulses of each calibration type averaged coherently over its
    packets, the replica reconstructed from them (TX RX TA / (EPDN APDN) on Sentinel-1A and 1B; on Sentinel-1C and 1D
    (mission 'S1C' or 'S1D'), which have no ta and apdn pulses and use signal type 11 for the tx isolation pulse, TX
    RX / EPDN), and the peak of its correlation with the nominal chirp (replica_delay; the packet data start at the
    nominal transmit time, so the peak time is the delay). Only calibration packets with the pulse length of the
    given echo packet, or all of them when none has it (in IW the calibration pulses are those of the first
    subswath for every subswath), and only those at the highest sampling rate among the calibration packets
    (undecimated in every product seen); up to max_packets of each type, each with a clear correlation peak; the tx
    type's own peak alone when the others are missing. -> (delay, packets used) or (None, 0)."""
    k = int(echo_packet)
    combo = REPLICA_CD if str(mission).upper() in ('S1C', 'S1D') else REPLICA_AB
    cal = (hdr['error_flag'] == 0) & (hdr['baq_mode'] == 0) & (hdr['quads'] > 0) & np.isin(hdr['signal_type'], list(combo))
    if cal.any():
        # the calibration pulses at the highest sampling rate only: early Sentinel-1C products also carry pulses
        # through each subswath's decimation filter (swath numbers 70 to 74 and 20 to 24), whose peaks sit up to
        # 9 ns elsewhere; mixed in, they moved an EW1 estimate by 14 ns (2 m)
        fs_all = np.array([sampling_frequency(c) for c in hdr['range_decimation'][cal]])
        full = np.zeros(len(cal), bool)
        full[np.nonzero(cal)[0][fs_all >= fs_all.max() * (1 - 1e-9)]] = True
        cal = full
    same = cal & (np.abs(hdr['tx_pulse_length'] - hdr['tx_pulse_length'][k]) < 1e-9)
    if not same.any():
        same = cal
    pulses, peaks, used, rep, fs = {}, {}, 0, None, None
    for st in combo:
        sel = np.nonzero(same & (hdr['signal_type'] == st))[0][:max_packets]
        if sel.size == 0:
            continue
        c = int(sel[0])
        fs_ = sampling_frequency(hdr['range_decimation'][c])
        rep_ = chirp(float(hdr['tx_start_frequency'][c]), float(hdr['tx_ramp_rate'][c]), float(hdr['tx_pulse_length'][c]), fs_)
        if rep is None:
            rep, fs = rep_, fs_
        z, _ = decode_user_data(data, hdr, sel)
        z = z[:, :int(2 * hdr['quads'][sel].min())].astype(np.complex128)
        n, L = z.shape[1], len(rep_)
        nfft = 1 << int(np.ceil(np.log2(n + L)))
        X = np.fft.ifft(np.fft.fft(z, nfft, axis=1) * np.conj(np.fft.fft(rep_, nfft))[None, :], axis=1)[:, :n]
        A = np.abs(X)
        good, t = [], []
        for r in range(A.shape[0]):
            m = int(np.argmax(A[r]))
            if not 0 < m < n - 1 or A[r, m] < 20 * np.median(A[r]):
                continue
            a, b, c3 = A[r, m - 1], A[r, m], A[r, m + 1]
            d = 0.5 * (a - c3) / (a - 2 * b + c3) if (a - 2 * b + c3) != 0 else 0.0
            good.append(r)
            t.append((m + d) / fs_)
        if not good:
            continue
        # coherent mean: each packet's phase at its correlation peak brought to the first good packet's
        zg = z[good]
        ph = np.angle(np.array([X[r, int(np.argmax(A[r]))] for r in good]))
        pulses[st] = (zg * np.exp(-1j * (ph - ph[0]))[:, None]).mean(0)
        peaks[st] = float(np.median(t))
        used += len(good)
    if all(st in pulses for st in combo):
        return replica_delay(pulses, combo, rep, fs), used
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


@_warnings.positional_options('bandwidth', 'window', 'antenna_length', 'moving_receiver', 'doppler_shift')
def tops_beam(meta, *, bandwidth=None, window=0.75, antenna_length=12.3, moving_receiver=True, doppler_shift=True):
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
    """The antenna patterns of an ESA AUX_CAL product: dict {(swath, polarisation): (angles [n] deg about the
    antenna's boresight, complex values [n])}, the elevation patterns as ESA's processor reads them (Level 1
    Detailed Algorithm Definition, 9.5: the pattern at the elevation angle less the roll), and under the keys
    ('azimuth', swath, polarisation) read_aux_cal_azimuth's dicts."""
    import xml.etree.ElementTree as ET
    r = ET.fromstring(_aux_xml(path, 'cal'))
    out = {('azimuth',) + k: v for k, v in read_aux_cal_azimuth(path).items()}
    for c in r.iter('calibrationParams'):
        e = c.find('elevationAntennaPattern')
        if e is None:
            continue
        v = np.array(e.find('values').text.split(), np.float64)
        v = v[0::2] + 1j * v[1::2]
        inc = float(e.find('elevationAngleIncrement').text)
        out[(c.find('swath').text, c.find('polarisation').text)] = ((np.arange(len(v)) - (len(v) - 1) / 2) * inc, v)
    return out


def read_aux_cal_azimuth(path):
    """The azimuth antenna patterns of an ESA AUX_CAL product: dict {(swath, polarisation): dict(array=(angles [n]
    deg from the steered beam's center, two-way power dB), element=(angles [m] deg from the antenna's broadside,
    two-way power dB: what a beam steered to that angle loses))}."""
    import xml.etree.ElementTree as ET
    r = ET.fromstring(_aux_xml(path, 'cal'))
    out = {}
    for c in r.iter('calibrationParams'):
        d = {}
        for key, tag in (('array', 'azimuthAntennaPattern'), ('element', 'azimuthAntennaElementPattern')):
            e = c.find(tag)
            if e is None:
                continue
            v = np.array(e.find('values').text.split(), np.float64)
            d[key] = ((np.arange(len(v)) - (len(v) - 1) / 2) * float(e.find('azimuthAngleIncrement').text), v)
        if d:
            out[(c.find('swath').text, c.find('polarisation').text)] = d
    return out


def read_aux_pp1(path):
    """ESA's processor parameters of a mission (AUX_PP1), those of its IW and EW SLC products: dict(gain {(swath,
    polarisation): the processor's gain}, geodetic {'IW' or 'EW': whether the elevation angle into the antenna
    patterns is counted from the ellipsoid's normal (geodeticElevationAnglesFlag: True or False; None where the file
    has no flag, as those made before ESA's IPF 003.92: the mission's convention then, elevation_nadir)}). The gains
    hold ESA's calibration of each beam and polarisation:
    their squares over the swath's PRF differ between the beams of a mission by up to 0.5 dB (Sentinel-1A's IW3
    against IW2), which no pattern in AUX_CAL carries. (An SLC annotation's processorScalingFactor is the gain
    squared times the processed range band over the raw sampling rate.)"""
    import xml.etree.ElementTree as ET
    r = ET.fromstring(_aux_xml(path, 'pp1'))
    gain, geodetic = {}, {}
    for prod in r.iter('product'):
        pid = prod.find('productId')
        slc = prod.find('slcProcParams')
        if pid is None or slc is None or pid.text not in ('IW_SLC__1', 'EW_SLC__1'):
            continue
        flag = slc.find('geodeticElevationAnglesFlag')
        geodetic[pid.text[:2]] = None if flag is None or not (flag.text or '').strip() else flag.text.strip().lower() == 'true'
        for sw in slc.iter('swathParams'):
            g = np.array(sw.find('gain').text.split(), np.float64)
            for k, pol in enumerate(('HH', 'HV', 'VV', 'VH')[:len(g)]):
                gain[(sw.find('swath').text, pol)] = float(g[k])
    if not gain:
        raise ValueError(f'{path}: no IW or EW SLC product parameters')
    return dict(gain=gain, geodetic=geodetic)


def read_aux_ins(path):
    """Parameters of an ESA AUX_INS product: dict(roll=(reference angle deg, reference height m, sensitivity deg/m),
    swst_bias s, azimuth_time_bias s, radar_frequency Hz, delta_tx_latch s, delta_t_suppr s, rx_variation {(swath,
    receive polarisation 'H' or 'V'): (gain trend coefficients [8], gain overshoot coefficients [5])} for
    receiver_gain). The antenna's roll at platform height h is reference angle - sensitivity (h - reference
    height)."""
    import re
    t = _aux_xml(path, 'ins')
    g = lambda tag: float(re.search(rf'<{tag}>([^<]+)<', t).group(1))
    rxv = {}
    for m in re.finditer(r'<swathParams>(.*?)</swathParams>', t, re.S):
        sw = re.search(r'<swath>([^<]+)<', m.group(1))
        for r in re.finditer(r'<rxVariationCorrectionParams>(.*?)</rxVariationCorrectionParams>', m.group(1), re.S):
            pol = re.search(r'<rxPolarisation>([^<]+)<', r.group(1))
            tr = re.search(r'<gainTrendCoefficients[^>]*>([^<]+)<', r.group(1))
            ov = re.search(r'<gainOvershootCoefficients[^>]*>([^<]+)<', r.group(1))
            if sw and pol and tr and ov:
                rxv[(sw.group(1).strip(), pol.group(1).strip())] = (np.array(tr.group(1).split(), np.float64),
                                                                    np.array(ov.group(1).split(), np.float64))
    return dict(roll=(g('referenceAntennaAngle'), g('referenceHeight'), g('rollSteeringSensitivity')), swst_bias=g('swstBias'),
                azimuth_time_bias=g('azimuthTimeBias'), radar_frequency=g('radarFrequency'), delta_tx_latch=g('deltaTXLatch'),
                delta_t_suppr=g('deltaTSuppr'), rx_variation=rxv)


def receiver_gain(coefficients, swst, pulse_length, n, fs):
    """The receiver's amplitude gain over the n samples (rate fs Hz) of a sampling window that opens swst seconds
    after the start of a transmitted pulse of pulse_length seconds (the packets' SWST and pulse length), by ESA's
    model (Level 1 Detailed Algorithm Definition, 9.2.3; coefficients: one entry of read_aux_ins's rx_variation):
    a gain trend in dB against the time t1 (microseconds) since the end of that pulse,
    (p0 + p1 t1 + p2 t1^2 + p3 t1^3 + p4 t1^4) / (q0 + q1 t1 + q2 t1^2), times an overshoot against the time ts since
    the first sample, a exp(-b ts) sin(d ts + phi) + c dB. Both are power gains; the raw samples divided by this
    amplitude (10^(dB / 20)) are ESA's corrected samples. On Sentinel-1A the gain rises by 0.4 dB over an IW
    sampling window (-0.2 to +0.2 dB in IW2); on Sentinel-1C and 1D it stays within 0.05 dB."""
    tr, ov = (np.asarray(c, np.float64) for c in coefficients)
    ts = np.arange(int(n)) / float(fs) * 1e6
    t1 = ts + (float(swst) + T_SUPPRESSED - float(pulse_length)) * 1e6
    trend = (tr[0] + t1 * (tr[1] + t1 * (tr[2] + t1 * (tr[3] + t1 * tr[4])))) / (tr[5] + t1 * (tr[6] + t1 * tr[7]))
    over = ov[0] * np.exp(-ov[1] * ts) * np.sin(ov[3] * ts + ov[4]) + ov[2]
    return 10.0 ** ((trend + over) / 20.0)


@_warnings.positional_options('reference_range', 'spreading', 'height', 'nadir')
def range_gain(meta, points, aux_cal, aux_ins, polarisation, *, reference_range=800e3, spreading=True, height=None, nadir=None):
    """ESA's range-dependent gain correction at points [..., 3] (local frame) of a burst (Level 1 Detailed Algorithm
    Definition, 6.1.2, 9.5, 9.6): the reciprocal of the complex elevation antenna pattern with the square root taken
    of its modulus only, the pattern (aux_cal: read_aux_cal's dict or a path) at the look angle from nadir in the
    zero-Doppler plane, from the antenna at the burst's middle pulse, less the roll (the measured one of the
    packets' attitude, meta['attitude'], or without it the steering law of aux_ins, read_aux_ins's dict or a path),
    and with spreading the range spreading loss (R / reference_range)^(3/2) in amplitude. -> complex [...].
    nadir: 'geodetic' counts the look angle from the ellipsoid's normal at the antenna, the angle in the antenna's
    own frame once the roll (which is geodetic) is taken off; 'geocentric' from the direction of the Earth's center,
    as ESA's processor does where its AUX_PP1 says so (0.036 degrees less at 34 degrees of latitude); default the
    mission's ELEVATION_NADIR (elevation_nadir).
    height: None takes the look angle of each point itself (points on the terrain, an SLC grid's). A number or a
    function dem(lat, lon) -> height above the ellipsoid (products.read_dem's) takes the angle of the surface at
    that height at the point's range and place along the track, for points that are not on the surface: a ground
    plane leaves the Earth's surface by a kilometre 110 km from where it touches, and the echo at a range comes from
    the surface there (100 m of height move the angle into the pattern by 0.011 degrees, 0.1 dB at a subswath's
    edge). Where the DEM has no height (open water) the surface is at 0."""
    from .io import local_to_ecf, ecf_to_geodetic
    from .raw import zero_doppler_points
    cal = read_aux_cal(aux_cal) if not isinstance(aux_cal, dict) else aux_cal
    ins = read_aux_ins(aux_ins) if not isinstance(aux_ins, dict) else aux_ins
    key = (meta['burst']['name'], str(polarisation).upper())
    if key not in cal:
        raise ValueError(f'the AUX_CAL product has no elevation pattern for {key}')
    ang, val = cal[key]
    P = len(meta['tx'])
    apc = 0.5 * (np.asarray(meta['tx'], np.float64) + np.asarray(meta['rcv'], np.float64))
    a = local_to_ecf(apc[P // 2], meta)
    vh = local_to_ecf(apc[-1], meta) - local_to_ecf(apc[0], meta)
    vh = vh / np.linalg.norm(vh) if np.linalg.norm(vh) > 0 else np.zeros(3)      # the direction of flight
    lat, lon, h = ecf_to_geodetic(a)
    ref, href, sens = ins['roll']
    roll = None
    if 'tx_time' in meta and meta.get('attitude') is not None and 'orbit' in meta:
        roll = measured_roll(meta['attitude'], meta['orbit'], float(np.asarray(meta['tx_time'], np.float64)[P // 2]))
    if roll is None:
        roll = ref - sens * (h - href)                         # the steering law, where the packets give no attitude
    la, lo = np.radians(lat), np.radians(lon)
    up = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    if nadir is None:
        nadir = elevation_nadir(meta.get('collector', ''))
    if nadir not in ('geodetic', 'geocentric'):
        raise ValueError(f"nadir must be 'geodetic' or 'geocentric', got {nadir!r}")
    if nadir == 'geocentric':
        up = a / np.linalg.norm(a)                             # the elevation angle counted from the Earth's center
    X = local_to_ecf(np.asarray(points, np.float64), meta)
    w = X - a
    y = w @ vh                                                  # along the track from the middle pulse
    wz = w - y[..., None] * vh                                  # in the zero-Doppler plane
    R = np.linalg.norm(wz, axis=-1)
    angle = lambda q: np.degrees(np.arccos(np.clip(-(q @ up) / np.linalg.norm(q, axis=-1), -1, 1)))
    if height is None:
        look = angle(wz)
    else:
        # the surface in the zero-Doppler plane of the middle pulse: points against range (and height, for a DEM)
        rk = np.linspace(float(np.min(R)) - 10.0, float(np.max(R)) + 10.0, 65)
        table = lambda hh: zero_doppler_points(np.repeat(a[None], len(rk), 0), np.repeat(vh[None], len(rk), 0), rk, 'right',
                                               height=float(hh)) - a
        if not callable(height):
            look = np.interp(R, rk, angle(table(height)))
        else:
            Rf, yf = R.ravel(), y.ravel()
            at = lambda T: np.stack([np.interp(Rf, rk, T[:, c]) for c in range(3)], -1)
            w0 = table(0.0)

            def dem_at(wq):
                la_, lo_, _ = ecf_to_geodetic(a + wq + yf[:, None] * vh)
                return np.nan_to_num(np.asarray(height(la_, lo_), np.float64).reshape(-1), nan=0.0)
            hq = dem_at(at(w0))
            hk = np.arange(np.floor(min(hq.min(), 0.0) / 250.0) * 250.0 - 500.0, max(hq.max(), 0.0) + 1500.0, 250.0)
            tabs = np.stack([table(v) for v in hk])            # [heights, ranges, 3]

            fr = np.clip((Rf - rk[0]) / (rk[1] - rk[0]), 0, len(rk) - 1 - 1e-9)
            ir = fr.astype(np.int64)
            tr = (fr - ir)[:, None]

            def surface(hv):                                    # bilinear in the table of (height, range)
                fh = np.clip((hv - hk[0]) / 250.0, 0, len(hk) - 1 - 1e-9)
                ih = fh.astype(np.int64)
                th = (fh - ih)[:, None]
                return ((tabs[ih, ir] * (1 - tr) + tabs[ih, ir + 1] * tr) * (1 - th)
                        + (tabs[ih + 1, ir] * (1 - tr) + tabs[ih + 1, ir + 1] * tr) * th)
            for _ in range(3):                                  # the surface point at this range holds its own height
                hq, hp = dem_at(surface(hq)), hq
            look = angle(surface(0.5 * (hq + hp))).reshape(R.shape)
    gpat = np.interp(look - roll, ang, val.real) + 1j * np.interp(look - roll, ang, val.imag)
    corr = np.exp(-1j * np.angle(gpat)) / np.sqrt(np.abs(gpat))
    if spreading:
        corr = corr * (R / reference_range) ** 1.5
    return corr
