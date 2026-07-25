from __future__ import annotations

import unittest
from unittest.mock import patch

from csslib.tools.calculations.remote import RemoteConfiguration, RemoteConnection


class RemoteConnectionConfigurationTests(unittest.TestCase):
    def test_connection_attempt_budget_is_reusable(self):
        configuration = RemoteConfiguration(
            server_ip="cluster.invalid",
            username="user",
            connection_attempts=3,
        )
        with patch.object(RemoteConnection, "connect") as connect:
            connection = RemoteConnection(configuration)

        self.assertEqual(connect.call_count, 3)
        self.assertEqual(configuration.connection_attempts, 3)
        connection.__del__()


if __name__ == "__main__":
    unittest.main()
