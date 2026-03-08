import cv2
import mediapipe as mp
import numpy as np
import math
import random

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7,
                       min_tracking_confidence=0.6)

class Particle:
    def __init__(self, x, y, element):
        self.x, self.y, self.element = x, y, element
        self.life = 1.0
        angle = random.uniform(0, 2 * math.pi)
        speed = random.uniform(1, 5)
        self.vx = math.cos(angle) * speed
        self.vy = math.sin(angle) * speed
        self.size = random.randint(3, 10)

    def update(self):
        self.x += self.vx
        self.y += self.vy
        self.life -= 0.03
        self.vy += 0.05
        return self.life > 0

    def draw(self, frame):
        alpha = max(0, self.life)
        r = int(self.size * alpha)
        if r < 1: return
        x, y = int(self.x), int(self.y)
        overlay = frame.copy()
        if self.element == "fire":
            colors = [(0,0,255),(0,100,255),(0,200,255),(0,255,255)]
            cv2.circle(overlay, (x,y), r, colors[int((1-alpha)*3)%4], -1)
        elif self.element == "water":
            cv2.circle(overlay, (x,y), r, (int(255*alpha),int(160*alpha),int(50*alpha)), -1)
        elif self.element == "lightning":
            cv2.circle(overlay, (x,y), max(1,r//2), (int(50*alpha),int(220*alpha),int(255*alpha)), -1)
            if random.random() < 0.3:
                cv2.line(overlay,(x,y),(x+random.randint(-25,25),y+random.randint(-25,25)),(255,255,150),1)
        elif self.element == "ice":
            pts = np.array([[x,y-r],[x+r,y],[x,y+r],[x-r,y]], np.int32)
            cv2.fillPoly(overlay, [pts], (int(220*alpha),int(240*alpha),int(255*alpha)))
        elif self.element == "nature":
            cv2.circle(overlay, (x,y), r, (int(50*alpha),int(255*alpha),int(50*alpha)), -1)
        elif self.element == "darkness":
            cv2.circle(overlay, (x,y), r, (int(200*alpha),0,int(200*alpha)), -1)
        cv2.addWeighted(overlay, alpha*0.8, frame, 1-alpha*0.8, 0, frame)

def draw_glow_circle(frame, cx, cy, radius, color, layers=5):
    for i in range(layers, 0, -1):
        overlay = frame.copy()
        cv2.circle(overlay, (cx,cy), radius + i*9, color, -1)
        cv2.addWeighted(overlay, 0.12*i/layers, frame, 1-0.12*i/layers, 0, frame)
    cv2.circle(frame, (cx,cy), radius, color, -1)

def draw_label(frame, text, cx, cy, color, t):
    fs = 0.9 * (1.0 + 0.08*math.sin(t*5))
    th = max(1, int(2*(1+0.08*math.sin(t*5))))
    (tw,_),_ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, fs, th)
    cv2.putText(frame, text, (cx-tw//2+2,cy+2), cv2.FONT_HERSHEY_DUPLEX, fs, (0,0,0), th+2, cv2.LINE_AA)
    cv2.putText(frame, text, (cx-tw//2,cy),     cv2.FONT_HERSHEY_DUPLEX, fs, color,   th,   cv2.LINE_AA)

def finger_states(lm):
    s = [1 if lm[4].x < lm[3].x else 0]
    for tip,pip in [(8,6),(12,10),(16,14),(20,18)]:
        s.append(1 if lm[tip].y < lm[pip].y else 0)
    return s  # [thumb, index, middle, ring, pinky]

def detect_gesture(lm):
    t,i,m,r,p = finger_states(lm)
    up = t+i+m+r+p
    if up == 0:                                         return "fire",      "FIREBALL 🔥"
    if up == 5:                                         return "water",     "WATER BOMB 💧"
    if i==1 and m==1 and r==0 and p==0 and t==0:       return "lightning", "LIGHTNING ⚡"
    if i==1 and m==0 and r==0 and p==0:                return "ice",       "ICE SPIKE 🧊"
    if t==1 and i==0 and m==0 and r==0 and p==0:       return "nature",    "NATURE 🌿"
    if p==1 and i==0 and m==0 and r==0:                return "darkness",  "DARK VOID 🌑"
    return None, None

ELEMENTS = {
    "fire":      {"color":(0,80,255),    "glow":(0,40,180)},
    "water":     {"color":(255,170,40),  "glow":(200,110,20)},
    "lightning": {"color":(50,230,255),  "glow":(20,160,200)},
    "ice":       {"color":(220,240,255), "glow":(160,200,255)},
    "nature":    {"color":(40,220,40),   "glow":(20,150,20)},
    "darkness":  {"color":(200,20,200),  "glow":(120,0,120)},
}

def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    particles, t, tick = [], 0.0, 0

    print("\n" + "="*48)
    print("  ✨  ELEMENTAL HAND MAGIC  |  Q = quit  ✨")
    print("="*48)
    print("  ✊ Fist         → 🔥 FIREBALL")
    print("  🖐 Open Hand    → 💧 WATER BOMB")
    print("  ✌ Peace/V      → ⚡ LIGHTNING")
    print("  ☝ Point        → 🧊 ICE SPIKE")
    print("  👍 Thumbs Up    → 🌿 NATURE")
    print("  🤙 Pinky Up     → 🌑 DARK VOID")
    print("="*48 + "\n")

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        t += 0.05

        res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        detected = False

        if res.multi_hand_landmarks:
            for hlm in res.multi_hand_landmarks:
                lm = hlm.landmark
                px = int(np.mean([lm[i].x*w for i in [0,1,5,9,13,17]]))
                py = int(np.mean([lm[i].y*h for i in [0,1,5,9,13,17]]))
                element, label = detect_gesture(lm)
                if element:
                    detected = True
                    cfg = ELEMENTS[element]
                    draw_glow_circle(frame, px, py, int(38+6*math.sin(t*4)), cfg["color"])
                    tick += 1
                    if tick % 2 == 0:
                        for _ in range(7): particles.append(Particle(px, py, element))
                    for c in mp_hands.HAND_CONNECTIONS:
                        cv2.line(frame,(int(lm[c[0]].x*w),int(lm[c[0]].y*h)),
                                       (int(lm[c[1]].x*w),int(lm[c[1]].y*h)),cfg["glow"],1,cv2.LINE_AA)
                    for idx in range(21):
                        cv2.circle(frame,(int(lm[idx].x*w),int(lm[idx].y*h)),3,cfg["color"],-1,cv2.LINE_AA)
                    draw_label(frame, label, px, py-70, cfg["color"], t)

        particles = [p for p in particles if p.update()]
        for p in particles: p.draw(frame)

        legend = [("FIST=FIRE",(0,80,255)),("OPEN=WATER",(255,160,40)),
                  ("V=LIGHTNING",(50,230,255)),("POINT=ICE",(200,240,255)),
                  ("THUMB=NATURE",(40,220,40)),("PINKY=DARK",(200,20,200))]
        lx = 8
        for txt, col in legend:
            cv2.putText(frame, txt, (lx, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
            lx += 158
        cv2.putText(frame,"ELEMENTAL MAGIC",(w//2-145,30),cv2.FONT_HERSHEY_DUPLEX,1.0,(180,180,255),1,cv2.LINE_AA)
        cv2.putText(frame,"Q=quit",(w-80,30),cv2.FONT_HERSHEY_SIMPLEX,0.5,(100,100,100),1,cv2.LINE_AA)

        cv2.imshow("Elemental Magic", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()

if __name__ == "__main__":
    main()
