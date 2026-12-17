#!/usr/bin/env python3
"""Minimal 32-bit arithmetic coder for finite-alphabet symbols (no deps)."""
import bisect

MASK = (1 << 32) - 1
HALF = 1 << 31
Q1 = 1 << 30
Q3 = 3 << 30


class BitWriter:
    def __init__(self):
        self.buf = bytearray()
        self.cur = 0
        self.nbits = 0

    def write(self, bit):
        self.cur = (self.cur << 1) | (bit & 1)
        self.nbits += 1
        if self.nbits == 8:
            self.buf.append(self.cur)
            self.cur = 0
            self.nbits = 0

    def finish(self):
        if self.nbits:
            self.buf.append(self.cur << (8 - self.nbits))
            self.cur = 0
            self.nbits = 0
        return bytes(self.buf)


class BitReader:
    def __init__(self, data):
        self.data = data
        self.pos = 0
        self.cur = 0
        self.nbits = 0

    def read(self):
        if self.nbits == 0:
            if self.pos >= len(self.data):
                return 0
            self.cur = self.data[self.pos]
            self.pos += 1
            self.nbits = 8
        bit = (self.cur >> (self.nbits - 1)) & 1
        self.nbits -= 1
        return bit


class ArithmeticEncoder:
    def __init__(self):
        self.low = 0
        self.high = MASK
        self.pending = 0
        self.bw = BitWriter()

    def _emit(self, bit):
        self.bw.write(bit)
        while self.pending > 0:
            self.bw.write(bit ^ 1)
            self.pending -= 1

    def encode(self, cum_low, cum_high, total):
        r = self.high - self.low + 1
        self.high = self.low + (r * cum_high) // total - 1
        self.low = self.low + (r * cum_low) // total
        while True:
            if self.high < HALF:
                self._emit(0)
            elif self.low >= HALF:
                self._emit(1)
                self.low -= HALF
                self.high -= HALF
            elif self.low >= Q1 and self.high < Q3:
                self.pending += 1
                self.low -= Q1
                self.high -= Q1
            else:
                break
            self.low = (self.low << 1) & MASK
            self.high = ((self.high << 1) | 1) & MASK

    def finish(self):
        self.pending += 1
        if self.low < Q1:
            self._emit(0)
        else:
            self._emit(1)
        return self.bw.finish()


class ArithmeticDecoder:
    def __init__(self, data):
        self.low = 0
        self.high = MASK
        self.br = BitReader(data)
        self.code = 0
        for _ in range(32):
            self.code = ((self.code << 1) | self.br.read()) & MASK

    def decode(self, cum_freqs, total):
        """cum_freqs: sorted list length N+1 starting at 0 ending at total.
        Returns symbol index."""
        r = self.high - self.low + 1
        scaled = ((self.code - self.low + 1) * total - 1) // r
        # clamp due to padding/edge
        if scaled < 0:
            scaled = 0
        if scaled >= total:
            scaled = total - 1
        sym = bisect.bisect_right(cum_freqs, scaled) - 1
        if sym >= len(cum_freqs) - 1:
            sym = len(cum_freqs) - 2
        cl = cum_freqs[sym]
        ch = cum_freqs[sym + 1]
        self.high = self.low + (r * ch) // total - 1
        self.low = self.low + (r * cl) // total
        while True:
            if self.high < HALF:
                pass
            elif self.low >= HALF:
                self.low -= HALF
                self.high -= HALF
                self.code -= HALF
            elif self.low >= Q1 and self.high < Q3:
                self.low -= Q1
                self.high -= Q1
                self.code -= Q1
            else:
                break
            self.low = (self.low << 1) & MASK
            self.high = ((self.high << 1) | 1) & MASK
            self.code = ((self.code << 1) | self.br.read()) & MASK
        return sym
