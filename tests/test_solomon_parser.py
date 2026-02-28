from pathlib import Path

from roteirizador.instances import parse_solomon


def test_parse_solomon_basic(tmp_path: Path) -> None:
    content = """C101
VEHICLE
NUMBER     CAPACITY
  2         50

CUSTOMER
CUST NO.  XCOORD.    YCOORD.    DEMAND   READY TIME   DUE DATE   SERVICE TIME
  0         40         50          0          0        200           0
  1         45         50         10         10        120          10
  2         50         50         20          0        140          10
"""
    file_path = tmp_path / "C101.txt"
    file_path.write_text(content, encoding="utf-8")

    instance = parse_solomon(file_path)

    assert len(instance.depots) == 1
    assert len(instance.farms) == 2
    assert len(instance.vehicles) == 2
    assert instance.distance_matrix is not None
    assert instance.time_matrix is not None
    assert instance.farms[0].id == 1
    assert instance.farms[1].demand_tons == 20

