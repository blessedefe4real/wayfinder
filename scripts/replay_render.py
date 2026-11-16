"""Render the mission replay video from a log made by scripts/replay_record.py.

    python scripts/replay_record.py 801 moved results/replay_mission.pkl
    python scripts/replay_render.py full docs/media/wayfinder_mission.mp4 3
"""
import pickle, sys, subprocess
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from matplotlib.collections import LineCollection

d = pickle.load(open("results/replay_mission.pkl", "rb")); L = d["log"]; N = len(L)
P = d["path"][:, :2]; PER = d["person"]; E = np.array([l["est"] for l in L])
x0, y0, res = d["grid"]
# true heading from motion (held when still)
th = np.zeros(N); h = 0.0
for i in range(1, N):
    dx, dy = P[i] - P[i - 1]
    if np.hypot(dx, dy) > 3: h = np.arctan2(dy, dx)
    th[i] = h
th[0] = th[1]
TRACK = next(i for i, l in enumerate(L) if l["phase"] == "track")
MARK = next((i for i, l in enumerate(L) if l["marks"] > 0), None)
SPEED = {}
maps = {}
last = None
for i, l in enumerate(L):
    if l["L"] is not None: last = l["L"]
    maps[i] = last

BLUE, ORANGE, PINK, INK, GREY, LIGHT, BG = "#2a78d6", "#eb6834", "#e87ba4", "#1f2328", "#9aa0a6", "#d7dadf", "#fbfbf9"
XL, YL = (-4900, 4500), (-5000, 1300)
LIDAR_ANG = np.linspace(-np.pi, np.pi, 360, endpoint=False)

def caption(i):
    t = i / 10
    if i < TRACK:
        return ("Route phase: n1 to n5", "No map is given. The learned pilot drives the report's route while lidar SLAM builds a map (right).")
    if MARK is not None and MARK - 100 <= i < MARK:
        return ("Something close ahead hasn't moved for 10 s", "The person always walks on when the robot is near, so this can't be them.")
    if MARK is not None and MARK <= i < MARK + 120:
        return ("It's moved furniture: remembered and driven round", "The stale-echo rule (step 12) marks it (x on the map) and the pilot steers past.")
    if i >= N - 40:
        return ("Mission complete", f"Stopped in front of the person at n6 after {N/10:.0f} s. No collisions.")
    return ("Follow phase: n5 to n6", "The CNN finds the person; a Kalman tracker keeps them in view. The map now only clears space, so the person never becomes furniture.")

fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG)
axW = fig.add_axes([0.03, 0.17, 0.46, 0.66]); axM = fig.add_axes([0.51, 0.17, 0.46, 0.66])
for ax in (axW, axM):
    ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor("white")
    for s in ax.spines.values(): s.set_color(LIGHT)
fig.text(0.03, 0.935, "Wayfinder v1.2: a full mission with no map", fontsize=19, fontweight="bold", color=INK)
fig.text(0.03, 0.895, "Simulated Pioneer P3-DX, held-out run 801, furniture moved 0.5 m from where anyone expected", fontsize=11.5, color="#5f6368")
axW.set_title("What is really there", fontsize=12.5, color=INK, loc="left")
axM.set_title("What the robot has mapped, and where it thinks it is", fontsize=12.5, color=INK, loc="left")
clock = fig.text(0.97, 0.935, "", fontsize=15, color=INK, ha="right", family="monospace")
cap1 = fig.text(0.03, 0.105, "", fontsize=14.5, fontweight="bold", color=INK)
cap2 = fig.text(0.03, 0.065, "", fontsize=12, color="#3c4043")
fig.text(0.97, 0.02, "blue: true pose and path   orange: robot's estimate   pink: person   grey: furniture", fontsize=9.5, color="#5f6368", ha="right")

# world panel static
for x1, y1, x2, y2 in d["segments"]: axW.plot([x1, x2], [y1, y2], color=INK, lw=2.2)
for cx, cy, r in d["circles"]: axW.add_patch(Circle((cx, cy), r, color=GREY, alpha=0.55, lw=0))
nodes = d["nodes"]
for j, (nx, ny) in enumerate(nodes):
    for ax in (axW, axM):
        ax.plot(nx, ny, marker="D", ms=5, color="#5f6368", zorder=3); ax.text(nx + 120, ny + 120, f"n{j+1}", fontsize=9, color="#5f6368")
n6 = PER[-1]
for ax in (axW, axM):
    ax.plot(*n6, marker="*", ms=10, color=PINK, zorder=3); ax.text(n6[0] + 150, n6[1] + 100, "n6", fontsize=9, color=PINK)
rays = LineCollection([], colors=BLUE, linewidths=0.4, alpha=0.18); axW.add_collection(rays)
trailW, = axW.plot([], [], color=BLUE, lw=1.4)
trailP, = axW.plot([], [], color=PINK, lw=1.0, alpha=0.6)
botW = Circle((0, 0), 260, color=BLUE, alpha=0.9, zorder=5); axW.add_patch(botW)
headW, = axW.plot([], [], color="white", lw=2, zorder=6)
estW = Circle((0, 0), 260, fill=False, ec=ORANGE, lw=1.6, ls="--", zorder=6); axW.add_patch(estW)
person = Circle((0, 0), 200, color=PINK, zorder=5); axW.add_patch(person)
# map panel
img = axM.imshow(np.zeros((10, 10)), origin="lower", cmap="Greys", vmin=-1, vmax=3,
                 extent=[x0, x0 + 140 * res, y0, y0 + 140 * res], interpolation="nearest", zorder=1)
trailM, = axM.plot([], [], color=ORANGE, lw=1.4, zorder=4)
botM = Circle((0, 0), 260, color=ORANGE, alpha=0.9, zorder=5); axM.add_patch(botM)
headM, = axM.plot([], [], color="white", lw=2, zorder=6)
bear, = axM.plot([], [], color=PINK, lw=1.4, ls=":", zorder=4)
stat, = axM.plot([], [], "x", color=ORANGE, ms=11, mew=2.5, zorder=7)

def draw(i):
    l = L[i]; p = P[i]; e = E[i]
    clock.set_text(f"t = {i/10:5.1f} s   {SPEED.get(i, 9)}x")
    a, b = caption(i); cap1.set_text(a); cap2.set_text(b)
    if l["lidar"] is not None:
        r = np.minimum(l["lidar"][::3], 6000); ang = th[i] + LIDAR_ANG[::3]
        rays.set_segments([[(p[0], p[1]), (p[0] + rr * np.cos(aa), p[1] + rr * np.sin(aa))] for rr, aa in zip(r, ang)])
    trailW.set_data(P[:i + 1, 0], P[:i + 1, 1])
    q = PER[:i + 1]; q = q[~np.isnan(q).any(1)]
    trailP.set_data(q[:, 0], q[:, 1])
    botW.center = p; headW.set_data([p[0], p[0] + 260 * np.cos(th[i])], [p[1], p[1] + 260 * np.sin(th[i])])
    estW.center = e[:2]
    if not np.isnan(PER[i]).any(): person.center = PER[i]; person.set_visible(True)
    else: person.set_visible(False)
    m = maps[i]
    if m is not None: img.set_data(np.clip(m.astype(np.float32), -1, 3).T); img.set_extent([x0, x0 + m.shape[0] * res, y0, y0 + m.shape[1] * res])
    trailM.set_data(E[:i + 1, 0], E[:i + 1, 1])
    botM.center = e[:2]; headM.set_data([e[0], e[0] + 260 * np.cos(e[2])], [e[1], e[1] + 260 * np.sin(e[2])])
    if l["bearing"] is not None:
        bear.set_data([e[0], e[0] + 1800 * np.cos(l["bearing"])], [e[1], e[1] + 1800 * np.sin(l["bearing"])])
    else: bear.set_data([], [])
    s = np.array(l["static"]) if l["static"] else np.zeros((0, 2))
    stat.set_data(s[:, 0] if len(s) else [], s[:, 1] if len(s) else [])

def frame_rgb():
    fig.canvas.draw(); return np.asarray(fig.canvas.buffer_rgba())[:, :, :3]

if __name__ == "__main__":
    if sys.argv[1] == "test":
        for i in map(int, sys.argv[2:]):
            draw(i); fig.savefig(f"results/replay_test_{i}.png", dpi=100, facecolor=BG)
    else:
        out, stride = sys.argv[2], int(sys.argv[3])
        tmp = out.replace(".mp4", ".part.mp4")
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720", "-r", "30", "-i", "-",
                               "-c:v", "libx264", "-crf", "20", "-preset", "veryfast", "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE)
        a, b = MARK - 100, MARK + 120                        # slow down round the stale-echo event
        idx = [0] * 60 + list(range(0, a, stride)) + list(range(a, b)) + list(range(b, N, stride)) + [N - 1] * 120
        for i in range(a, b): SPEED[i] = 3
        for k, i in enumerate(idx):
            draw(i); ff.stdin.write(frame_rgb().tobytes())
        ff.stdin.close(); assert ff.wait() == 0
        import os; os.replace(tmp, out); print("frames", len(idx))
