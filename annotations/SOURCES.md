# Scene provenance

| Scene / file | Origin | Author | Source | License |
|---|---|---|---|---|
| `SampleRoomScan` — `data/SampleRoomScan.ply` | Third-party room-scan sample ("RoomScan LiDAR PLY sample", quick LiDAR point-cloud sample) | maxch | https://sketchfab.com/3d-models/roomscan-lidar-ply-sample-ff44fcea495a4a9d9e5e6bf76ef89464 | CC Attribution (CC BY), as stated on the Sketchfab model page, retrieved 2026-12-05 |
| `SampleRoomScan2` — `data/SampleRoomScan2.ply` | Third-party room-scan sample ("Room scan 3D point cloud", 681,270-point bathroom scan exported with Scaniverse) | Scaniverse | https://sketchfab.com/3d-models/room-scan-3d-point-cloud-a40070a716054773bc39adbe4811e186 | CC Attribution-ShareAlike (CC BY-SA), as stated on the Sketchfab model page, retrieved 2026-12-05 |
| `SyntheticRoom` — `data/SyntheticRoom.ply` | Repo-generated indoor room (floor, ceiling, four walls, box-like furniture, sparse sensor noise); deterministic seed `20261205` | This repository | `src/generate_synthetic_room.py` (generated with NumPy only) | Original generated data for this repository; no third-party content |

The two Sketchfab assets are credited above under the licenses displayed on
their model pages and are retained here only as evaluation samples. The
synthetic room is the held-out scene in `manifest.json` and is reproducible by
running `python src/generate_synthetic_room.py` from the repository root. It
contains no copied geometry from the third-party scans.
