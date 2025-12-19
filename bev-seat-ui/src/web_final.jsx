import React, {
  useMemo,
  useState,
  useEffect,
  useRef,
} from "react";

/* ============================================================
   공통 상수 / 유틸
============================================================ */

const ROW_PIX = 28; // 디버그 BEV 셀 높이
const COL_PIX = 28; // 디버그 BEV 셀 너비

const SEAT_W = 72;
const SEAT_H = 72;
const GRID_GAP = 12;

// Bus UI: 6행 × 3열
// Aisle는 세로 5칸만 사용(마지막 한 칸은 12번 좌석)
const AISLE_W = SEAT_W;
const AISLE_H = SEAT_H * 5;

const clamp01 = (x) => Math.max(0, Math.min(1, x));

function cellBgRGBA(intensity) {
  return `rgba(239, 68, 68, ${clamp01(intensity)})`;
}

/** OR aggregation (BEV -> UI 반전 포함) */
function aggregateOR(bev, cells) {
  if (!bev.length) return 0;
  const H = bev.length;      // 행 개수
  const W = bev[0].length;   // 열 개수

  let prod = 1.0;
  for (const [r, c] of cells) {
    // 🔽 상하 반전
    const rr = H - 1 - r;
    // 🔽 좌우 반전
    const cc = W - 1 - c;

    const v = bev[rr]?.[cc] ?? 0;
    prod *= 1 - clamp01(v);
  }
  return 1 - prod;
}

/* -------------------------
   Gaussian Tile (좌석용)
-------------------------- */
function GaussianTile({ width, height, amp, sigmaPx = 16 }) {
  const ref = useRef(null);
  useEffect(() => {
    const cvs = ref.current;
    if (!cvs) return;
    cvs.width = width;
    cvs.height = height;
    const ctx = cvs.getContext("2d");

    ctx.clearRect(0, 0, width, height);

    const x = width / 2;
    const y = height / 2;
    const R = sigmaPx * 3;

    const grad = ctx.createRadialGradient(x, y, 0, x, y, R);
    grad.addColorStop(0, `rgba(239,68,68,${0.45 * amp})`);
    grad.addColorStop(0.5, `rgba(239,68,68,${0.15 * amp})`);
    grad.addColorStop(1, "rgba(239,68,68,0)");

    ctx.fillStyle = grad;
    ctx.fillRect(x - R, y - R, 2 * R, 2 * R);
  }, [width, height, amp, sigmaPx]);

  return (
    <canvas
      ref={ref}
      style={{ position: "absolute", inset: 0, pointerEvents: "none" }}
    />
  );
}

/* -------------------------
   Multi Gaussian for aisle
-------------------------- */
function MultiGaussianTile({ width, height, points, sigmaPx = 14 }) {
  const ref = useRef(null);
  useEffect(() => {
    const cvs = ref.current;
    if (!cvs) return;
    cvs.width = width;
    cvs.height = height;
    const ctx = cvs.getContext("2d");

    ctx.clearRect(0, 0, width, height);

    points?.forEach(({ x, y, amp }) => {
      const R = sigmaPx * 3;

      const grad = ctx.createRadialGradient(x, y, 0, x, y, R);
      grad.addColorStop(0, `rgba(59,130,246,${0.45 * amp})`);
      grad.addColorStop(0.5, `rgba(59,130,246,${0.15 * amp})`);
      grad.addColorStop(1, "rgba(59,130,246,0)");

      ctx.fillStyle = grad;
      ctx.fillRect(x - R, y - R, 2 * R, 2 * R);
    });
  }, [width, height, points, sigmaPx]);

  return (
    <canvas
      ref={ref}
      style={{ position: "absolute", inset: 0, pointerEvents: "none" }}
    />
  );
}

/* -------------------------
   Regions (좌석 + 통로)
   - BEV: 6행 × 12열
   - Bus UI: 6행 × 3열
     col1: 왼쪽 좌석, col2: Aisle + 12번, col3: 오른쪽 좌석
-------------------------- */
const regions = [
  // 왼쪽 세로 좌석 열 (col 1)
  {
    id: "1",
    type: "seat",
    cells: [
      [0, 0],[0, 1],
      [1, 0],[1, 1],
    ],
    ui: { row: 1, col: 1 },
  },
  {
    id: "2",
    type: "seat",
    cells: [
      [2, 0],[2, 1],
      [3, 0],[3, 1],
    ],
    ui: { row: 2, col: 1 },
  },
  {
    id: "3",
    type: "seat",
    cells: [
      [4, 0],[4, 1],
      [5, 0],[5, 1],
    ],
    ui: { row: 3, col: 1 },
  },
  {
    id: "4",
    type: "seat",
    cells: [
      [6, 0],[6, 1],
      [7, 0],[7, 1],
    ],
    ui: { row: 4, col: 1 },
  },
  {
    id: "5",
    type: "seat",
    cells: [
      [8, 0],[8, 1],
      [9, 0],[9, 1],
    ],
    ui: { row: 5, col: 1 },
  },
  {
    id: "11",
    type: "seat",
    cells: [
      [10, 0],[10, 1],
      [11, 0],[11, 1],
    ],
    ui: { row: 6, col: 1 },
  },

  // 가운데 Aisle (col 2, row 1~5 사용 → row 6은 12번 좌석용으로 비워둠)
  {
    id: "Aisle",
    type: "aisle",
    cells: [
      [0, 2],[0, 3],
      [1, 2],[1, 3],
      [2, 2],[2, 3],
      [3, 2],[3, 3],
      [4, 2],[4, 3],
      [5, 2],[5, 3],
      [6, 2],[6, 3],
      [7, 2],[7, 3],
      [8, 2],[8, 3],
      [9, 2],[9, 3],
    ],
    ui: { row: 1, col: 2, rowSpan: 5, colSpan: 1 },
  },

  // 가운데 맨 아래 12번 좌석
  {
    id: "12",
    type: "seat",
    cells: [
      [10, 2],[10, 3],
      [11, 2],[11, 3],
    ],
    ui: { row: 6, col: 2 },
  },

  // 오른쪽 세로 좌석 열 (col 3)
  {
    id: "6",
    type: "seat",
    cells: [
      [0, 4],[0, 5],
      [1, 4],[1, 5],
    ],
    ui: { row: 1, col: 3 },
  },
  {
    id: "7",
    type: "seat",
    cells: [
      [2, 4],[2, 5],
      [3, 4],[3, 5],
    ],
    ui: { row: 2, col: 3 },
  },
  {
    id: "8",
    type: "seat",
    cells: [
      [4, 4],[4, 5],
      [5, 4],[5, 5],
    ],
    ui: { row: 3, col: 3 },
  },
  {
    id: "9",
    type: "seat",
    cells: [
      [6, 4],[6, 5],
      [7, 4],[7, 5],
    ],
    ui: { row: 4, col: 3 },
  },
  {
    id: "10",
    type: "seat",
    cells: [
      [8, 4],[8, 5],
      [9, 4],[9, 5],
    ],
    ui: { row: 5, col: 3 },
  },
  {
    id: "13",
    type: "seat",
    cells: [
      [10, 4],[10, 5],
      [11, 4],[11, 5],
    ],
    ui: { row: 6, col: 3 },
  },
];

/** Aisle points (BEV->UI 반전 포함) */
function aislePointsForTile(bev, cells, tileW, tileH) {
  if (!cells?.length || !bev.length) return [];

  const H = bev.length;
  const W = bev[0].length;

  const rows = cells.map(([r]) => r);
  const cols = cells.map(([, c]) => c);
  const rmin = Math.min(...rows);
  const rmax = Math.max(...rows);
  const cmin = Math.min(...cols);
  const cmax = Math.max(...cols);

  return cells.map(([r, c]) => {
    const rr = H - 1 - r;
    const cc = W - 1 - c;

    const amp = clamp01(bev[rr]?.[cc] ?? 0);

    const nx = (c - cmin) / (cmax - cmin || 1);
    const ny = (r - rmin) / (rmax - rmin || 1);

    return {
      x: (0.15 + 0.7 * nx) * tileW,
      y: (0.15 + 0.7 * ny) * tileH,
      amp,
    };
  });
}

/* ============================================================
   Bus UI
============================================================ */
function BusUI({ bev }) {
  const regionViews = useMemo(() => {
    return regions.map((reg) => {
      if (reg.type === "seat") {
        const amp = aggregateOR(bev, reg.cells);
        return { ...reg, amp };
      } else {
        const points = aislePointsForTile(bev, reg.cells, AISLE_W, AISLE_H);
        const avg =
          points.reduce((s, p) => s + p.amp, 0) / (points.length || 1);
        return { ...reg, points, amp: avg };
      }
    });
  }, [bev]);

  return (
    <div style={{ marginTop: 0 }}>
      <h3 style={{ textAlign: "center", marginBottom: 16, marginTop: 0 }}>
        버스 내부 현황
      </h3>

      <div style={{ display: "flex", justifyContent: "center" }}>
        <div
          style={{
            display: "grid",
            gridTemplateColumns: `repeat(3, ${SEAT_W}px)`,
            gridTemplateRows: `repeat(6, ${SEAT_H}px)`,
            gap: GRID_GAP,
            justifyItems: "stretch",
            alignItems: "stretch",
          }}
        >
          {regionViews.map((reg) => {
            const colSpan = reg.ui.colSpan || 1;
            const rowSpan = reg.ui.rowSpan || 1;
            const gridColumn = `${reg.ui.col} / span ${colSpan}`;
            const gridRow = `${reg.ui.row} / span ${rowSpan}`;

            if (reg.type === "seat") {
              const occupied = reg.amp > 0.05;
              return (
                <div key={reg.id} style={{ gridColumn, gridRow }}>
                  <div
                    style={{
                      position: "relative",
                      width: "100%",
                      height: "100%",
                      borderRadius: 16,
                      border: `1px solid ${occupied ? "#b91c1c" : "#a7f3d0"}`,
                      background: occupied ? "#fee2e2" : "#ecfdf5",
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "center",
                      fontWeight: 700,
                      color: occupied ? "#991b1b" : "#064e3b",
                      overflow: "hidden",
                    }}
                  >
                    <GaussianTile width={SEAT_W} height={SEAT_H} amp={reg.amp} />
                    <span style={{ position: "relative", zIndex: 2 }}>
                      {reg.id}
                    </span>
                  </div>
                </div>
              );
            }

            // Aisle
            return (
              <div key={reg.id} style={{ gridColumn, gridRow }}>
                <div
                  style={{
                    position: "relative",
                    width: "100%",
                    height: "100%",
                    borderRadius: 16,
                    border: "1px solid #93c5fd",
                    background: "#eff6ff",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    fontWeight: 700,
                    color: "#1e3a8a",
                    overflow: "hidden",
                  }}
                >
                  <MultiGaussianTile
                    width={AISLE_W}
                    height={AISLE_H}
                    points={reg.points}
                  />
                  <span style={{ zIndex: 2 }}>{reg.id}</span>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}

/* ============================================================
   CCTV + 위험행동 알림 패널
============================================================ */
function CCTVPanel({
  onClickCctv1 = () => {},
  onClickCctv2 = () => {},
  onClickCctv3 = () => {},
  riskActions = [],
}) {
  return (
    <div
      style={{
        marginTop: 40,
        display: "flex",
        flexDirection: "column",
        alignItems: "stretch",
        gap: 20,
      }}
    >
      {/* CCTV 1 */}
      <button
        style={{
          width: 180,
          height: 70,
          borderRadius: 60,
          background: "#60a5fa",
          border: "none",
          fontSize: 20,
          fontWeight: 600,
          color: "white",
          cursor: "pointer",
        }}
        onClick={onClickCctv1}
      >
        CCTV 1
      </button>

      {/* CCTV 2 */}
      <button
        style={{
          width: 180,
          height: 70,
          borderRadius: 60,
          background: "#60a5fa",
          border: "none",
          fontSize: 20,
          fontWeight: 600,
          color: "white",
          cursor: "pointer",
        }}
        onClick={onClickCctv2}
      >
        CCTV 2
      </button>

      {/* CCTV 3 */}
      <button
        style={{
          width: 180,
          height: 70,
          borderRadius: 60,
          background: "#60a5fa",
          border: "none",
          fontSize: 20,
          fontWeight: 600,
          color: "white",
          cursor: "pointer",
        }}
        onClick={onClickCctv3}
      >
        CCTV 3
      </button>

      {/* 위험행동 알림 */}
      <div
        style={{
          marginTop: 8,
          padding: 12,
          width: 180,
          minHeight: 120,
          maxHeight: 180,
          overflowY: "auto",
          borderRadius: 12,
          border: "1px solid #fecaca",
          background: "#fef2f2",
          display: "flex",
          flexDirection: "column",
          gap: 8,
        }}
      >
        <strong style={{ fontSize: 14, color: "#b91c1c" }}>
          위험 행동 알림
        </strong>

        {riskActions.length === 0 ? (
          <div style={{ fontSize: 13, color: "#b91c1c" }}>
            현재 위험 행동이 감지되지 않았습니다.
          </div>
        ) : (
          riskActions.map((ra, i) => {
            const now = new Date().toLocaleTimeString("ko-KR", {
              hour12: false,
            });
            return (
              <div
                key={`${ra.id}-${i}`}
                style={{ fontSize: 13, color: "#b91c1c" }}
              >
                {now}: {ra.action} 발생!
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}

/* CCTV 1 결과 모달 */
function CCTV1Modal({ open, onClose, frame }) {
  if (!open) return null;

  const src = `/api/cctv1_image?frame=${frame}&t=${Date.now()}`;

  return (
    <div
      style={{
        position: "fixed",
        inset: 0,
        background: "rgba(0,0,0,0.4)",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        zIndex: 1000,
      }}
      onClick={onClose}
    >
      <div
        style={{
          background: "white",
          padding: 16,
          borderRadius: 12,
          maxWidth: "80vw",
          maxHeight: "80vh",
        }}
        onClick={(e) => e.stopPropagation()}
      >
        <div
          style={{
            marginBottom: 8,
            display: "flex",
            justifyContent: "space-between",
          }}
        >
          <strong>CCTV 1 승차 카운팅</strong>
          <button onClick={onClose}>닫기</button>
        </div>
        <img
          src={src}
          alt="cctv1"
          style={{ maxWidth: "100%", maxHeight: "70vh", display: "block" }}
        />
      </div>
    </div>
  );
}

/* CCTV 2 결과 모달 */
function CCTV2Modal({ open, onClose, frame }) {
  if (!open || !frame) return null;
  //const src = `/api/cctv2_image?frame=${encodeURIComponent(frame)}&t=${Date.now()}`;
  const src = `/api/cctv2_image?cctv2_frame=${encodeURIComponent(frame)}&t=${Date.now()}`;

  return (
    <div
      style={{
        position: "fixed",
        inset: 0,
        background: "rgba(0,0,0,0.4)",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        zIndex: 1000,
      }}
      onClick={onClose}
    >
      <div
        style={{
          background: "white",
          padding: 16,
          borderRadius: 12,
          maxWidth: "80vw",
          maxHeight: "80vh",
        }}
        onClick={(e) => e.stopPropagation()}
      >
        <div
          style={{
            marginBottom: 8,
            display: "flex",
            justifyContent: "space-between",
          }}
        >
          <strong>CCTV 2 행동 인식 결과</strong>
          <button onClick={onClose}>닫기</button>
        </div>

        <img
          src={src}
          alt="cctv2"
          style={{ maxWidth: "100%", maxHeight: "70vh", display: "block" }}
        />
      </div>
    </div>
  );
}

/* CCTV 3 결과 모달
   - 현재는 CCTV2와 같은 입력 이미지를 사용한다고 해서 cctv2_image를 재사용
   - 나중에 /api/cctv3_image 만들면 src만 그걸로 바꾸면 됨
*/
function CCTV3Modal({ open, onClose, frame }) {
  if (!open || !frame) return null;
  const src = `/api/cctv3_image?cctv3_frame=${encodeURIComponent(frame)}&t=${Date.now()}`;

  return (
    <div
      style={{
        position: "fixed",
        inset: 0,
        background: "rgba(0,0,0,0.4)",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        zIndex: 1000,
      }}
      onClick={onClose}
    >
      <div
        style={{
          background: "white",
          padding: 16,
          borderRadius: 12,
          maxWidth: "80vw",
          maxHeight: "80vh",
        }}
        onClick={(e) => e.stopPropagation()}
      >
        <div
          style={{
            marginBottom: 8,
            display: "flex",
            justifyContent: "space-between",
          }}
        >
          <strong>CCTV 3 하차 카운팅</strong>
          <button onClick={onClose}>닫기</button>
        </div>

        <img
          src={src}
          alt="cctv3"
          style={{ maxWidth: "100%", maxHeight: "70vh", display: "block" }}
        />
      </div>
    </div>
  );
}


function PassengerTrendChart({ data }) {
  if (!data.length) {
    return (
      <div
        style={{
          height: "100%",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          color: "#94a3b8",
        }}
      >
        데이터 없음
      </div>
    );
  }

  const maxVal = Math.max(1, ...data);
  const n = data.length;

  const getX = (i) => {
    if (n === 1) return 150;         // 하나만 있을 땐 가운데 찍기
    return (i / (n - 1)) * 300;      // 여러 개면 0~300 사이로 분포
  };

  const points = data
    .map((v, i) => {
      const x = getX(i);
      const y = 180 - (v / maxVal) * 150;
      return `${x},${y}`;
    })
    .join(" ");

  return (
    <svg width="100%" height="100%" viewBox="0 0 300 180">
      {/* 배경 grid */}
      <rect x="0" y="0" width="300" height="180" fill="#f0f9ff" />

      {/* grid lines */}
      {[1, 2, 3, 4].map((g) => (
        <line
          key={g}
          x1="0"
          y1={(180 / 5) * g}
          x2="300"
          y2={(180 / 5) * g}
          stroke="#dbeafe"
          strokeWidth="1"
        />
      ))}

      {/* 라인 */}
      {n > 1 && (
        <polyline
          fill="none"
          stroke="#0284c7"
          strokeWidth="3"
          points={points}
        />
      )}

      {/* 점 */}
      {data.map((v, i) => {
        const x = getX(i);
        const y = 180 - (v / maxVal) * 150;
        return <circle key={i} cx={x} cy={y} r="4" fill="#0284c7" />;
      })}
    </svg>
  );
}

/* ============================================================
   Dashboard
============================================================ */
export default function BusDashboard() {
  // 재생용 (여러 프레임 순차 재생)
  // CCTV1 (승차 카운팅용)
  const [cctv1Frames, setCctv1Frames] = useState([]);   // CCTV1 frame 이름들
  const [cctv1FrameIdx, setCctv1FrameIdx] = useState(0);
  const cctv1Frame = cctv1Frames[cctv1FrameIdx] || null;

  // CCTV2 (행동/BEV/좌석점유용)
  const [cctv2Frames, setCctv2Frames] = useState([]);   // CCTV2 frame 이름들
  const [cctv2FrameIdx, setCctv2FrameIdx] = useState(0);
  const cctv2Frame = cctv2Frames[cctv2FrameIdx] || null;

  // CCTV3 (하차 카운팅용)
  const [cctv3Frames, setCctv3Frames] = useState([]);   // CCTV3 frame 이름들
  const [cctv3FrameIdx, setCctv3FrameIdx] = useState(0);
  const cctv3Frame = cctv3Frames[cctv3FrameIdx] || null;

  const [playing, setPlaying] = useState(true); // 자동 재생 on/off


  const [bev, setBev] = useState([]);
  const [passengerCount, setPassengerCount] = useState(0); // 현재 버스 내부 인원
  const [onCount, setOnCount] = useState(0);                // 누적 승차 인원
  const [offCount, setOffCount] = useState(0);              // 누적 하차 인원
  const [congestion, setCongestion] = useState(0);

  const [riskActions, setRiskActions] = useState([]);

  const [showCctv1, setShowCctv1] = useState(false);
  const [showCctv2, setShowCctv2] = useState(false);
  const [showCctv3, setShowCctv3] = useState(false);

  const [trend, setTrend] = useState([]);

  // 마지막 요청 ID를 저장하는 ref
  const lastRequestIdRef = useRef(0);

  // ---------------- frame_list 불러오기 ----------------
  /*
  useEffect(() => {
    
    async function loadFrames() {
      try {
        //const res = await fetch("/api/frame_list");
        const res = await fetch("/api/cctv2/frame_list");
        const data = await res.json();
        if (data.frames && data.frames.length > 0) {
          setFrames(data.frames);
          setFrameIdx(0);
        }
      } catch (e) {
        console.error("frame_list error", e);
      }
    }
    loadFrames(); 

  }, []);*/

  useEffect(() => {
    async function loadCctv1Frames() {
      try {
        const res = await fetch("/api/cctv1/frame_list");
        const data = await res.json();
        if (data.frames?.length > 0) {
          setCctv1Frames(data.frames);
          setCctv1FrameIdx(0);
        }
      } catch (e) {
        console.error("cctv1 frame_list error", e);
      }
    }
    loadCctv1Frames();
  }, []);

  useEffect(() => {
    async function loadCctv2Frames() {
      try {
        const res = await fetch("/api/cctv2/frame_list");
        const data = await res.json();
        if (data.frames?.length > 0) {
          setCctv2Frames(data.frames);
          setCctv2FrameIdx(0);
        }
      } catch (e) {
        console.error("cctv2 frame_list error", e);
      }
    }
    loadCctv2Frames();
  }, []);

  useEffect(() => {
    async function loadCctv3Frames() {
      try {
        const res = await fetch("/api/cctv3/frame_list");
        const data = await res.json();
        if (data.frames?.length > 0) {
          setCctv3Frames(data.frames);
          setCctv3FrameIdx(0);
        }
      } catch (e) {
        console.error("cctv3 frame_list error", e);
      }
    }
    loadCctv3Frames();
  }, []);


  // ---------------- 현재 frame 정보 불러오기 ----------------
  useEffect(() => {
    if (!cctv2Frame) return;

    const requestId = ++lastRequestIdRef.current;

    async function loadFrameInfo() {
      try {
        const q = encodeURIComponent(cctv2Frame);
        const res = await fetch(`/api/frame_info?frame=${q}`);
        // CCTV2 타임라인 기준으로 frame_info 조회
        //const res = await fetch(`/api/frame_info?cctv2_frame=${q}`);
        
        const data = await res.json();
        if (data.error) {
          console.error(data.error);
          return;
        }

        // 최신 요청만 반영
        if (requestId !== lastRequestIdRef.current) return;

        setBev(data.bev || []);
        setPassengerCount(data.passenger_count ?? 0);
        setCongestion(data.congestion_level ?? 0);
        setRiskActions(data.risk_actions || []);
        setOnCount(data.on_count ?? 0);
        setOffCount(data.off_count ?? 0);
      } catch (err) {
        console.error("API error:", err);
      }
    }

    loadFrameInfo();
  }, [cctv2Frame]);

  // 승객수 추이 업데이트
  useEffect(() => {
    setTrend((t) => [...t, passengerCount]);
  }, [passengerCount]);

  // ---------------- 자동 재생 (1초 간격) ----------------
  useEffect(() => {
    if (!playing) return;

    const id = setInterval(() => {
      // CCTV1
      setCctv1FrameIdx((idx) =>
        cctv1Frames.length > 0 ? (idx + 1) % cctv1Frames.length : idx
      );

      // CCTV2
      setCctv2FrameIdx((idx) =>
        cctv2Frames.length > 0 ? (idx + 1) % cctv2Frames.length : idx
      );

      // CCTV3
      setCctv3FrameIdx((idx) =>
        cctv3Frames.length > 0 ? (idx + 1) % cctv3Frames.length : idx
      );
    }, 1000);

    return () => clearInterval(id);
  }, [playing, cctv1Frames, cctv2Frames, cctv3Frames]);

  // 디버그용 셀 토글
  const toggleCell = (r, c) => {
    setBev((prev) => {
      const n = prev.map((row) => row.slice());
      n[r][c] = n[r][c] > 0 ? 0 : 1;
      return n;
    });
  };

  return (
    <div style={{ padding: 24, fontFamily: "Pretendard, sans-serif" }}>
      {/* 상단 헤더 */}
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          paddingBottom: 16,
          borderBottom: "1px solid #ddd",
          marginBottom: 24,
        }}
      >
        <div>
          <h1 style={{ margin: 0, fontSize: 28, fontWeight: 800 }}>
            첨단 30번
          </h1>
          <p style={{ margin: 0, color: "#555" }}>운전자: 리바이 아커만</p>
          {cctv2Frame && (
            <p style={{ margin: 0, color: "#777", fontSize: 12 }}>
              Frame: {cctv2Frame}
            </p>
          )}
        </div>

        <div style={{ textAlign: "right" }}>
          <div style={{ fontSize: 16, color: "#444" }}>
            {new Date().toLocaleString("ko-KR")}
          </div>
          <button
            style={{
              marginTop: 8,
              padding: "4px 12px",
              borderRadius: 999,
              border: "1px solid #60a5fa",
              background: playing ? "#eff6ff" : "#ffffff",
              cursor: "pointer",
              fontSize: 12,
            }}
            onClick={() => setPlaying((p) => !p)}
          >
            {playing ? "일시정지" : "재생"}
          </button>
        </div>
      </div>

      {/* 전체 좌우 레이아웃 */}
      <div style={{ display: "flex", gap: 32, alignItems: "flex-start" }}>
        {/* 좌측 패널 */}
        <div style={{ width: 360 }}>
          {/* 실시간 승객 현황 */}
          <div
            style={{
              border: "1px solid #ddd",
              borderRadius: 12,
              padding: 16,
              marginBottom: 24,
            }}
          >
            <h3 style={{ margin: 0, marginBottom: 12, textAlign: "center" }}>
              실시간 승객 현황
            </h3>

            <div style={{ display: "flex", justifyContent: "space-around" }}>
              <div style={{ textAlign: "center" }}>
                <div style={{ color: "#777" }}>승객수</div>
                <div style={{ fontSize: 54, fontWeight: 700 }}>
                  {passengerCount}
                </div>
                <div style={{ color: "#777" }}>명</div>
              </div>

              <div
                style={{
                  width: 1,
                  background: "#bbb",
                  height: "100px",
                  marginTop: 10,
                }}
              />

              <div style={{ textAlign: "center" }}>
                <div style={{ color: "#777" }}>혼잡도</div>
                <div style={{ fontSize: 54, fontWeight: 700 }}>
                  {congestion}
                </div>
                <div style={{ color: "#777" }}>Lv</div>
              </div>
            </div>

            {/* 승차/하차 요약 */}
            <div
              style={{
                marginTop: 8,
                fontSize: 13,
                color: "#555",
                textAlign: "center",
              }}
            >
              승차: <strong>{onCount}</strong>명 / 하차:{" "}
              <strong>{offCount}</strong>명
            </div>
          </div>

          {/* 승객수 추이 */}
          <div
            style={{
              border: "1px solid #ddd",
              borderRadius: 12,
              padding: 16,
            }}
          >
            <h3 style={{ margin: 0, marginBottom: 12, textAlign: "center" }}>
              승객수 추이
            </h3>

            <div
              style={{
                height: 180,
                background: "#f0f9ff",
                borderRadius: 12,
                border: "1px solid #dbeafe",
              }}
            >
              <PassengerTrendChart data={trend} />
            </div>
          </div>
        </div>

        {/* 우측: Bus UI + CCTV/알림 패널 */}
        <div
          style={{
            flexGrow: 1,
            display: "flex",
            gap: 32,
            alignItems: "flex-start",
          }}
        >
          <div style={{ flexGrow: 1 }}>
            <BusUI bev={bev} />
          </div>

          <CCTVPanel
            onClickCctv1={() => setShowCctv1(true)}
            onClickCctv2={() => setShowCctv2(true)}
            onClickCctv3={() => setShowCctv3(true)}
            riskActions={riskActions}
          />
        </div>
      </div>

      {/* 디버그 BEV */}
      <div style={{ marginTop: 40 }}>
        <h3>Debug: BEV grid (click to toggle)</h3>

        {bev.map((row, r) => (
          <div
            key={r}
            style={{
              display: "grid",
              gridTemplateColumns: `repeat(${row.length}, ${COL_PIX}px)`,
            }}
          >
            {row.map((v, c) => (
              <div
                key={c}
                onClick={() => toggleCell(r, c)}
                style={{
                  width: COL_PIX - 2,
                  height: ROW_PIX - 2,
                  margin: 1,
                  borderRadius: 6,
                  background: cellBgRGBA(v),
                  border: "1px solid #ddd",
                  cursor: "pointer",
                }}
              />
            ))}
          </div>
        ))}
      </div>

      {/* CCTV2 결과 모달 */}
      <CCTV2Modal
        open={showCctv2}
        onClose={() => setShowCctv2(false)}
        frame={cctv2Frame}
      />

      {/* CCTV1 결과 모달 */}
      <CCTV1Modal
        open={showCctv1}
        onClose={() => setShowCctv1(false)}
        frame={cctv1Frame}
      />

      {/* CCTV3 결과 모달 */}
      <CCTV3Modal
        open={showCctv3}
        onClose={() => setShowCctv3(false)}
        frame={cctv3Frame}
      />
    </div>
  );
}
