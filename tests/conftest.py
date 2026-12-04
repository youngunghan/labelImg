# Preload a current MSVC runtime before test collection can import PyQt5.
# Keep this import before any PyQt5 import.
import libs.msvc_runtime
