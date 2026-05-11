from geopy.geocoders import Nominatim
from geopy.extra.rate_limiter import RateLimiter

lat, lon = 15.630557, 78.72065154

geo = Nominatim(user_agent="encroach_lookup", timeout=20)  # increase timeout
reverse = RateLimiter(
    geo.reverse,
    min_delay_seconds=1,      # be polite
    max_retries=5,            # retry on timeout
    error_wait_seconds=3.0,   # wait then retry
    swallow_exceptions=False
)

loc = reverse((lat, lon), zoom=14, language="en", addressdetails=True)
print(loc.address)
print(loc.raw.get("address", {}))
