from prometheus_client import Counter

# Cache metrics
CACHE_HITS = Counter("cache_hits_total", "Total cache hits", ["type"])  # type: get_json
CACHE_MISSES = Counter("cache_misses_total", "Total cache misses", ["type"])  # type: get_json