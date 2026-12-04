"""CPU checks for the final run: adaptive levels up to 100%, and the KV tier band.

    python -m adacache.tests.test_final
"""
from types import SimpleNamespace

from adacache.tests import test_step3 as T
from adacache.tiered_store import HI, LO


def test_levels_up_to_100_fit_more_states():
    def fill(**kw):
        sim = T.Sim(T._store(pages=32, **kw))
        for i in range(60):
            sim.put(i)
        return sim
    s75 = fill()
    s100 = fill(ADACACHE_LEVELS="0.25,0.5,0.75,1.0")
    tiers = [s100.st.tier[s] for s in s100.data]
    print(f"  32 pages: 75% cap holds {len(s75.data)} states, 100% cap holds {len(s100.data)} "
          f"({tiers.count(LO)} fp8, {tiers.count(HI)} full)")
    assert len(s100.data) > len(s75.data) and s100.st.level == 4
    for s in s100.data:                      # every cached state still restores closely
        assert T._rel(s100.get(s), s100.data[s]) < 0.05
    s100.st.check()


def test_kv_tier_band_stops_flapping():
    from sglang.srt.mem_cache.kv_precision import tier
    from sglang.srt.mem_cache.kv_precision.config import AdaptiveKVPrecisionConfig
    assert hasattr(tier.AdaptiveKVPrecision, "_held_target_for"), "tier.py patch missing"
    cfg = AdaptiveKVPrecisionConfig()        # 70/80/90% -> 25/50/75%
    trace = [0.71, 0.66] * 60 + [0.81, 0.74] * 30 + [0.50] * 5

    def changes(band):
        old = tier._HYSTERESIS
        tier._HYSTERESIS = band
        try:
            fake = SimpleNamespace(_config=cfg, _held_target=0.0)
            seen, last = 0, None
            for u in trace:
                t = tier.AdaptiveKVPrecision._held_target_for(fake, u)
                if t != last:
                    seen, last = seen + 1, t
            return seen, last
        finally:
            tier._HYSTERESIS = old
    raw, _ = changes(0.0)
    banded, final = changes(0.10)
    print(f"  flapping usage trace: {raw} target changes without the band, {banded} with it")
    assert raw > 100 and banded <= 4 and final == 0.0


if __name__ == "__main__":
    import logging
    logging.disable(logging.INFO)
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            print(name)
            fn()
    print("all final-run tests passed")
