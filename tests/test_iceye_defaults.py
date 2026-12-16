"""ICEYE's CPHD files state no troposphere delay (TDTropoSRP zero) while ICEYE's images include the correction (an
image without it lies about 6 m in ground range from theirs). read_cphd removes the standard atmosphere's delay by
default for an ICEYE file that states none, with a note; troposphere=False keeps the delay, and files of other
producers that state none (simulated files among them) are read as before.

Simulated data: a spotlight written by sim.write_cphd, the collector's name rewritten."""
import re
import warnings

import numpy as np
import pytest

from fastsar import _cphdxml, io, sim

LAT, LON = 35.0, -106.0


def rewrite(src, dst, name):
    r = _cphdxml.open_cphd(src)
    x = re.sub(rb'<CollectorName>[^<]*</CollectorName>', b'<CollectorName>' + name.encode() + b'</CollectorName>',
               r.cphd_details.get_cphd_bytes())
    m = r.signal_map(0)
    _cphdxml.write_cphd(dst, x, [r.read_pvp_array(0)], [m[..., 0].astype(np.float64) + 1j * m[..., 1]])
    return dst


@pytest.fixture(scope='module')
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp('iceye')
    col = sim.make_collect(res=0.5, scene=100.0, r0=20e3, graze_deg=60.0)
    S = sim.simulate_brute(col, np.array([[10.0, -5.0, 0.0]]), np.array([1.0]))
    base = str(d / 'base.cphd')
    sim.write_cphd(base, col, S, LAT, LON, scene=80.0)
    return dict(base=base, iceye=rewrite(base, str(d / 'iceye.cphd'), 'ICEYE-X99'),
                other=rewrite(base, str(d / 'other.cphd'), 'OTHER-1'))


def read(path, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return io.read_cphd(path, meta=True, **kw)


def test_iceye_files_get_the_modeled_troposphere(files):
    c, m = read(files['iceye'])
    cm, mm = read(files['iceye'], troposphere='model')
    assert np.array_equal(c['S'], cm['S']) and any("an ICEYE file" in n for n in m['notes'])
    assert any('modeled troposphere delay' in n for n in m['notes'])
    k, _ = read(files['iceye'], troposphere=False)
    b, mb = read(files['base'])
    assert np.array_equal(k['S'], b['S']) and not np.array_equal(c['S'], b['S'])
    assert not any('ICEYE' in n or 'troposphere' in n for n in mb['notes'])


def test_other_files_that_state_no_delay_are_read_as_before(files):
    o, mo = read(files['other'])
    b, _ = read(files['base'])
    assert np.array_equal(o['S'], b['S']) and not any('troposphere' in n for n in mo['notes'])
    assert not io._iceye_zero_delay(type('C', (), {'CollectorName': 'ICEYE-X1'})(), np.array([1e-9]))
