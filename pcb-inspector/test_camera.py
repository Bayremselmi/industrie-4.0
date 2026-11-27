import cv2, os, time

backs = {"DSHOW": cv2.CAP_DSHOW, "MSMF": cv2.CAP_MSMF} if os.name == "nt" else {"ANY": cv2.CAP_ANY}
for i in range(5):
    for name, b in backs.items():
        cap = cv2.VideoCapture(i, b)
        if not cap.isOpened():
            cap.release(); continue
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        t, n, best = time.time(), 0, None
        while time.time() - t < 3:
            ok, f = cap.read()
            if ok:
                n, best = n + 1, f
        if best is not None:
            fn = f"cam{i}_{name}.jpg"
            cv2.imwrite(fn, best)
            print(f"camera {i} [{name}] : {n} images en 3s, luminosite {best.mean():.1f}, {best.shape[1]}x{best.shape[0]} -> {fn}")
        else:
            print(f"camera {i} [{name}] : ouverte mais aucune image")
        cap.release()
print("Termine. Ouvre les fichiers camX_*.jpg pour voir quelle camera donne une vraie image.")
