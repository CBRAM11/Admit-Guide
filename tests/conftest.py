import os

# Keep test runs from writing profile logs into the repository.
os.environ.setdefault("ADMIT_GUIDE_PROFILE_LOG", "off")
