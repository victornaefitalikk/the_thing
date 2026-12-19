import unittest

from tools.memory_diagnostics import format_memory_size, get_process_memory_info


class MemoryDiagnosticsTests(unittest.TestCase):
    def test_formats_mebibytes_and_gibibytes(self):
        self.assertEqual(format_memory_size(0), "0 MB")
        self.assertEqual(format_memory_size(512 * 1024 * 1024), "512 MB")
        self.assertEqual(format_memory_size(1536 * 1024 * 1024), "1.50 GB")

    def test_process_memory_result_is_platform_safe(self):
        result = get_process_memory_info()
        if result is None:
            return
        self.assertGreaterEqual(result["working_set_bytes"], 0)
        self.assertGreaterEqual(result["private_bytes"], 0)
        self.assertGreaterEqual(result["peak_working_set_bytes"], 0)
        self.assertGreaterEqual(result["page_faults"], 0)


if __name__ == "__main__":
    unittest.main()
