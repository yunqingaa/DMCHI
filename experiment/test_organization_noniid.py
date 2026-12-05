import unittest

import organization_noniid_experiment as experiment


class FakeTrace(list):
    def __init__(self, resource, activities):
        super().__init__(
            {"concept:name": activity, "org:resource": resource}
            for activity in activities
        )
        self.attributes = {}


class PartitionTests(unittest.TestCase):
    def setUp(self):
        self.traces = [
            FakeTrace(chr(65 + index // 4), ["start", str(index % 3)])
            for index in range(20)
        ]

    def test_iid_is_complete_disjoint_and_balanced(self):
        clients = experiment.balanced_iid_partition(23, seed=42)
        flattened = [int(index) for client in clients for index in client]
        self.assertEqual(sorted(flattened), list(range(23)))
        self.assertEqual(len(flattened), len(set(flattened)))
        self.assertLessEqual(max(map(len, clients)) - min(map(len, clients)), 1)

    def test_organization_groups_do_not_cross_clients(self):
        clients, keys = experiment.organization_partition(self.traces, seed=42)
        owners = {}
        flattened = []
        for client_id, client in enumerate(clients):
            for index in client:
                index = int(index)
                flattened.append(index)
                key = keys[index]
                if key in owners:
                    self.assertEqual(owners[key], client_id)
                owners[key] = client_id
        self.assertEqual(sorted(flattened), list(range(len(self.traces))))
        audit = experiment.partition_audit(self.traces, clients, keys)
        self.assertGreater(audit["resource_jsd"], 0.0)


if __name__ == "__main__":
    unittest.main()
