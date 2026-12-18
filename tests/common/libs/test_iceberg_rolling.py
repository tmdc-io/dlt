from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from pyiceberg.catalog import load_catalog
from pyiceberg.partitioning import PartitionField, PartitionSpec
from pyiceberg.schema import Schema
from pyiceberg.transforms import IdentityTransform
from pyiceberg.types import LongType, NestedField, StringType
import pytest
from pyiceberg.exceptions import CommitFailedException

from dlt.common.destination.exceptions import DestinationTerminalException
from dlt.common.libs import pyiceberg as pyiceberg_writer
from dlt.common.libs.pyiceberg import merge_iceberg_table, write_iceberg_table
from dlt.common.libs.pyiceberg import _composite_scan_filter


def test_compressed_target_across_batches(tmp_path: Path) -> None:
    target = 256 * 1024
    catalog = load_catalog(
        "local", type="sql", uri="sqlite:///:memory:", warehouse=tmp_path.as_uri()
    )
    catalog.create_namespace("ns")
    schema = Schema(NestedField(1, "id", LongType()), NestedField(2, "payload", StringType()),
                    NestedField(3, "region", LongType()))
    data = pa.table({"id": range(300_000), "payload": ["x" * 128] * 300_000,
                     "region": [0, 1] * 150_000})
    for name, spec in (
        ("plain", PartitionSpec()),
        ("partitioned", PartitionSpec(PartitionField(
            source_id=3, field_id=1000, transform=IdentityTransform(), name="region"
        ))),
    ):
        table = catalog.create_table(("ns", name), schema=schema, partition_spec=spec,
                                     properties={"write.target-file-size-bytes": str(target),
                                                 "write.parquet.compression-codec": "gzip"})
        write_iceberg_table(table, data.to_reader(max_chunksize=4096), "append")
        files = [task.file for task in table.scan().plan_files()]
        sizes = [f.file_size_in_bytes for f in files]
        partitions = 1 if name == "plain" else 2
        assert len(files) > partitions
        assert sum(size < target for size in sizes) <= partitions
        assert max(sizes) < target * 1.2
        for f in files:
            with table.io.new_input(f.file_path).open() as stream:
                assert stream.seek(0, 2) == f.file_size_in_bytes
                assert pq.read_metadata(stream).row_group(0).column(0).compression == "GZIP"
        assert sorted(table.scan(selected_fields=("id",)).to_arrow()["id"].to_pylist()) == list(range(300_000))
        if name == "partitioned":
            rows = table.scan(row_filter="region == 1").to_arrow()["id"].to_pylist()
            assert sorted(rows) == list(range(1, 300_000, 2))
        write_iceberg_table(table, data.slice(0, 13).to_reader(), "replace")
        assert table.scan().to_arrow().num_rows == 13
        merge_iceberg_table(
            table, pa.table({"id": [2, 20], "payload": ["update", "insert"], "region": [0, 1]}),
            {"x-merge-strategy": "upsert", "columns": {"id": {"name": "id", "data_type": "bigint", "primary_key": True}}},
            name,
        )
        result = table.scan().to_arrow().to_pylist()
        assert len(result) == 14
        assert {row["payload"] for row in result if row["id"] in (2, 20)} == {"update", "insert"}


def test_composite_scan_filter_rejects_nan() -> None:
    data = pa.table({"key": [1.0, float("nan")], "line": [1, 1]})

    with pytest.raises(ValueError, match="Cannot create expression literal from NaN"):
        _composite_scan_filter(data, ["key", "line"])


@pytest.mark.parametrize("key_count,sized", [(4, False), (5, True)])
def test_large_composite_merge(tmp_path: Path, key_count: int, sized: bool) -> None:
    catalog = load_catalog(
        "local", type="sql", uri="sqlite:///:memory:", warehouse=tmp_path.as_uri()
    )
    catalog.create_namespace("ns")
    keys = [f"key_{i}" for i in range(key_count)]
    incoming = pa.table({name: range(i, i + 105_000) for i, name in enumerate(keys)})
    incoming = incoming.append_column("payload", pa.array([1] * len(incoming)))
    matched = incoming.slice(0, 500).set_column(key_count, "payload", pa.array([0] * 500))
    unrelated = matched.set_column(0, keys[0], pa.array(range(1, 501)))
    existing = pa.concat_tables([matched, unrelated, unrelated.slice(0, 1)])
    properties = {"write.target-file-size-bytes": "262144"} if sized else {}
    table = catalog.create_table(("ns", "items"), schema=existing.schema, properties=properties)
    table.append(existing)
    schema = {
        "x-merge-strategy": "upsert",
        "columns": {
            key: {"name": key, "data_type": "bigint", "primary_key": True} for key in keys
        },
    }
    sort_keys = [(key, "ascending") for key in keys]
    expected = pa.concat_tables([incoming, unrelated, unrelated.slice(0, 1)]).sort_by(sort_keys)

    for _ in range(2):
        merge_iceberg_table(table, incoming.to_reader(), schema, "items")
        assert table.scan().to_arrow().sort_by(sort_keys).equals(expected)


@pytest.mark.parametrize("sized", [False, True])
def test_composite_merge_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sized: bool
) -> None:
    catalog = load_catalog(
        "local", type="sql", uri="sqlite:///:memory:", warehouse=tmp_path.as_uri()
    )
    catalog.create_namespace("ns")
    existing = pa.table({"document": [1, 2], "line": [1, 2], "payload": [0, 0]})
    properties = {"write.target-file-size-bytes": "262144"} if sized else {}
    table = catalog.create_table(("ns", "items"), schema=existing.schema, properties=properties)
    table.append(existing)
    concurrent_table = catalog.load_table(("ns", "items"))
    concurrent_rows = pa.table({"document": [1], "line": [2], "payload": [5]})
    scan = table.scan
    scan_count = 0

    def scan_with_concurrent_append(**kwargs):
        nonlocal scan_count
        result = scan(**kwargs)
        scan_count += 1
        if scan_count == 2:
            concurrent_table.append(concurrent_rows)
        return result

    monkeypatch.setattr(table, "scan", scan_with_concurrent_append)
    schema = {
        "x-merge-strategy": "upsert",
        "columns": {
            key: {"name": key, "data_type": "bigint", "primary_key": True}
            for key in ("document", "line")
        },
    }
    incoming = existing.set_column(2, "payload", pa.array([1, 1]))
    monkeypatch.setattr(pyiceberg_writer, "sleep", lambda seconds: None)
    with pytest.raises(DestinationTerminalException) as error:
        merge_iceberg_table(table, incoming.to_reader(), schema, "items")
    assert isinstance(error.value.__cause__, CommitFailedException)
    sort_keys = [("document", "ascending"), ("line", "ascending")]
    actual = catalog.load_table(("ns", "items")).scan().to_arrow().sort_by(sort_keys)
    assert actual.equals(pa.concat_tables([existing, concurrent_rows]).sort_by(sort_keys))
