import { useCallback, useEffect, useRef, useState } from "react";
import "./App.css";

// VITE_API_BASE_URL=/api is used by the phone/tablet setup (the web server forwards /api to the backend).
const API = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";
// Kiosk mode: only the camera, full screen. Open the site with ?kiosk=1 or press "Kiosk mode".
const KIOSK_AT_START = (() => {
  try { return new URLSearchParams(window.location.search).get("kiosk") === "1"; } catch { return false; }
})();

// How often the live camera sends a frame for recognition (milliseconds).
// Recognition runs on the CPU and takes roughly half a second per image,
// so values below about 1000 will not make results appear any faster.
const LIVE_INTERVAL_MS = 1500;
const IDLE_INTERVAL_MS = 2000; // slower checking while nobody is in front of the camera
const IDLE_AFTER_EMPTY_FRAMES = 3; // empty frames in a row before the camera counts as idle
const GREETING_GAP_MS = 300000; // the same person is greeted aloud at most once per 5 minutes
const THANK_YOU_HOLD_MS = 2000; // a finished attendance stays on screen this long after the person leaves
const MAX_PHOTOS = 5;
// What the person is asked to do for each of the 5 registration photos.
const REG_POSES = [
  "Look straight at the camera",
  "Turn your head slightly to the LEFT",
  "Turn your head slightly to the RIGHT",
  "Tilt your chin up a little",
  "Tilt your chin down a little",
];
const LIVE_MAX_WIDTH = 640; // pixels; larger camera frames are shrunk before upload

// Today's date as YYYY-MM-DD in the browser's local time.
function todayString() {
  return new Date().toLocaleDateString("en-CA");
}

// Friendly text for the errors the browser gives when the camera cannot start.
function cameraErrorText(err) {
  if (err?.name === "NotAllowedError") {
    return "Camera permission was denied. Allow camera access in your browser and try again.";
  }
  if (err?.name === "NotFoundError") return "No camera was found on this computer.";
  if (err?.name === "NotReadableError") return "The camera is being used by another application.";
  return `Could not start the camera: ${err?.message || err}`;
}

// "2026-11-12T09:05:00" -> "09:05:00"
function timeOf(iso) {
  return iso ? iso.slice(11, 19) : "—";
}

const GALLERY_OPTIONS = [
  { id: "registered", label: "Registered people" },
  { id: "lfw", label: "Dataset (LFW)" },
  { id: "both", label: "Both" },
];

function GalleryToggle({ value, onChange }) {
  return (
    <div className="mode-toggle" role="radiogroup" aria-label="Gallery to compare against">
      {GALLERY_OPTIONS.map((option) => (
        <button
          key={option.id}
          type="button"
          role="radio"
          aria-checked={value === option.id}
          className={`mode-option ${value === option.id ? "active" : ""}`}
          onClick={() => onChange(option.id)}
        >
          {option.label}
        </button>
      ))}
    </div>
  );
}

async function request(path, options = {}) {
  let response;

  try {
    response = await fetch(`${API}${path}`, options);
  } catch {
    throw new Error(
      "Cannot connect to the backend. Make sure FastAPI is running on port 8000. " +
        "If the API status shows connected, the backend may have hit an error on this request: look for a traceback in the backend window."
    );
  }

  const data = await response.json().catch(() => ({}));

  if (!response.ok) {
    throw new Error(
      data.detail || data.message || `Request failed (${response.status})`
    );
  }

  return data;
}

function Icon({ children }) {
  return <span className="nav-icon" aria-hidden="true">{children}</span>;
}

function App() {
  const [page, setPage] = useState(KIOSK_AT_START ? "live" : "dashboard");
  const [kiosk, setKiosk] = useState(KIOSK_AT_START);
  const [backend, setBackend] = useState("checking");
  const [health, setHealth] = useState(null);
  const [people, setPeople] = useState([]);
  const [loadingPeople, setLoadingPeople] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [busy, setBusy] = useState(false);

  const [recognitionFile, setRecognitionFile] = useState(null);
  const [recognitionPreview, setRecognitionPreview] = useState("");
  const [threshold, setThreshold] = useState(0.45);
  const [galleryMode, setGalleryMode] = useState("both");
  const [recognitionResult, setRecognitionResult] = useState(null);

  const [personName, setPersonName] = useState("");
  const [personAddress, setPersonAddress] = useState("");
  const [personRemarks, setPersonRemarks] = useState("");
  const [regPhotos, setRegPhotos] = useState([]); // [{ file, url }]
  const [history, setHistory] = useState([]);

  const recognizeInput = useRef(null);
  const registerInput = useRef(null);

  // ---- Live camera -------------------------------------------------------
  const [liveOn, setLiveOn] = useState(false);
  const [liveResult, setLiveResult] = useState(null);
  const [liveFrame, setLiveFrame] = useState(null); // {w, h} of the analysed frame
  const [liveError, setLiveError] = useState("");

  const videoRef = useRef(null);
  const streamRef = useRef(null);
  // `id` changes on every start so an old loop can never keep running
  // after the camera was stopped and started again.
  const loopRef = useRef({ running: false, id: 0, timer: null });
  const [markAttendance, setMarkAttendance] = useState(true);
  // Spoken hints ("Move closer", "Too dark"...). Remembered per browser.
  const [voiceOn, setVoiceOn] = useState(() => {
    try { return localStorage.getItem("voiceOn") !== "0"; } catch { return true; }
  });
  const lastSpoken = useRef({ text: "", at: 0 });
  const [voices, setVoices] = useState([]);
  const [voiceName, setVoiceName] = useState(() => {
    try { return localStorage.getItem("voiceName") || ""; } catch { return ""; }
  });
  useEffect(() => {
    if (!("speechSynthesis" in window)) return undefined;
    const load = () => setVoices(window.speechSynthesis.getVoices().filter((v) => /^en/i.test(v.lang)));
    load();
    window.speechSynthesis.addEventListener("voiceschanged", load);
    return () => window.speechSynthesis.removeEventListener("voiceschanged", load);
  }, []);
  // Brightest-sounding voices first. Used when no voice has been picked.
  const VOICE_PREFERENCE = ["Aria", "Jenny", "Zira", "Samantha", "Google US English", "Female"];
  // "Automatic": a bright voice that is stored on this computer (starts at once,
  // works offline) comes first; online voices only if no local one matches.
  function autoVoice() {
    for (const word of VOICE_PREFERENCE) {
      const local = voices.find((v) => v.localService && v.name.includes(word));
      if (local) return local;
    }
    for (const word of VOICE_PREFERENCE) {
      const found = voices.find((v) => v.name.includes(word));
      if (found) return found;
    }
    return voices.find((v) => v.localService) || voices[0] || null;
  }
  function pickVoice() {
    if (voiceName) {
      const chosen = voices.find((v) => v.name === voiceName);
      if (chosen) return chosen;
    }
    return autoVoice();
  }
  const [voiceRate, setVoiceRate] = useState(() => {
    try { return Number(localStorage.getItem("voiceRate")) || 1.15; } catch { return 1.15; }
  });
  const idleState = useRef({ empty: 0, hadFace: false, lastKnownAt: 0, lastKnown: null });
  const lastGreeted = useRef({}); // person id -> time they were last greeted aloud
  // Spoken only (never shown). Before 12:00: "Anna, good morning".
  // Later in the day: "Anna, authorized". Then the remarks typed at
  // registration are read out. Change the hour or the words here.
  function spokenGreeting(name, remarks) {
    const hour = new Date().getHours(); // this computer's local time
    const first = hour < 12 ? `${name}, good morning.` : `${name}, authorized.`;
    return remarks ? `${first} ${remarks}` : first;
  }
  function speak(text) {
    if (!voiceOn || !text || !("speechSynthesis" in window)) return;
    const now = Date.now();
    if (text === lastSpoken.current.text && now - lastSpoken.current.at < 6000) return;
    lastSpoken.current = { text, at: now };
    if (window.speechSynthesis.speaking) window.speechSynthesis.cancel(); // only if still talking
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = "en-US"; // change for another language, e.g. "si-LK"
    const voice = pickVoice();
    if (voice) utterance.voice = voice;
    utterance.pitch = 1.3;  // higher = more cheerful (0 to 2)
    utterance.rate = voiceRate; // speed, chosen on the Live camera page
    utterance.volume = 1;
    window.speechSynthesis.speak(utterance);
  }
  const livenessRequired = Boolean(health?.liveness_required);
  const settingsRef = useRef({ threshold, galleryMode, markAttendance, livenessRequired });

  useEffect(() => {
    settingsRef.current = { threshold, galleryMode, markAttendance, livenessRequired };
  }, [threshold, galleryMode, markAttendance, livenessRequired]);

  const stopCamera = useCallback(() => {
    loopRef.current.running = false;
    clearTimeout(loopRef.current.timer);

    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }

    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }

    setLiveOn(false);
    setLiveResult(null);
    setLiveFrame(null);
    idleState.current = { empty: 0, hadFace: false, lastKnownAt: 0, lastKnown: null };
  }, []);

  async function runLiveLoop() {
    const state = loopRef.current;
    const runId = ++state.id;
    const alive = () => state.running && state.id === runId;

    while (alive()) {
      const startedAt = Date.now();
      const video = videoRef.current;

      if (video && video.videoWidth > 0) {
        try {
          // Larger camera pictures are shrunk before sending: the backend works
          // at a small size anyway, so a smaller upload is faster and costs nothing.
          const shrink = Math.min(1, LIVE_MAX_WIDTH / video.videoWidth);
          const canvas = document.createElement("canvas");
          canvas.width = Math.round(video.videoWidth * shrink);
          canvas.height = Math.round(video.videoHeight * shrink);
          canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);

          const blob = await new Promise((resolve) =>
            canvas.toBlob(resolve, "image/jpeg", 0.8)
          );

          if (!alive()) break;
          if (!blob) throw new Error("Could not capture a frame from the camera.");

          const { threshold: t, galleryMode: m, markAttendance: mark, livenessRequired: needLive } =
            settingsRef.current;
          const form = new FormData();
          form.append("file", blob, "frame.jpg");

          // Attendance is only ever marked for registered people, so it is
          // skipped when the dataset-only gallery is selected. With anti-spoofing
          // on, the backend also judges every frame: photos and phone screens
          // are not recognised as a live person and never mark attendance.
          const markFlag = mark && m !== "lfw";

          const data = await request(
            `/compare-galleries?threshold=${encodeURIComponent(t)}&mode=${encodeURIComponent(m)}&mark_attendance=${markFlag}&check_liveness=${needLive}&quality_check=true`,
            { method: "POST", body: form }
          );

          if (!alive()) break;
          const idle = idleState.current;
          if (data?.status === "no_face") {
            idle.empty += 1;
            // Just after a successful attendance, keep the "Thank you" result on
            // screen for a few seconds instead of flipping straight to "no face".
            const holding = idle.lastKnown && Date.now() - idle.lastKnownAt < THANK_YOU_HOLD_MS;
            if (!holding) {
              idle.lastKnown = null;
              setLiveResult(data);
            }
          } else {
            idle.empty = 0;
            if (data?.status === "recognized" && data?.liveness?.status !== "spoof") {
              idle.lastKnown = data;
              idle.lastKnownAt = Date.now();
            } else {
              idle.lastKnown = null;
            }
            setLiveResult(data);
          }
          setLiveFrame({ w: canvas.width, h: canvas.height });
          setLiveError("");
        } catch (err) {
          if (!alive()) break;
          setLiveError(err.message);
        }
      }

      // Wait for the rest of the interval. The next frame is only sent after
      // the previous request finished, so requests never pile up.
      // While the room is empty the camera checks less often, which saves battery
      // and keeps a tablet cool when the camera stays on all day.
      const every = idleState.current.empty >= IDLE_AFTER_EMPTY_FRAMES ? IDLE_INTERVAL_MS : LIVE_INTERVAL_MS;
      const wait = Math.max(0, every - (Date.now() - startedAt));
      await new Promise((resolve) => {
        state.timer = setTimeout(resolve, wait);
      });
    }
  }

  async function startCamera() {
    setLiveError("");
    setLiveResult(null);

    if (!navigator.mediaDevices?.getUserMedia) {
      setLiveError(
        "This browser cannot use the camera. Use a recent Chrome, Edge or Firefox on localhost or HTTPS."
      );
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
        audio: false,
      });

      const video = videoRef.current;
      if (!video) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }

      streamRef.current = stream;
      video.srcObject = stream;
      await video.play();

      setLiveOn(true);
      loopRef.current.running = true;
      runLiveLoop();
    } catch (err) {
      stopCamera();
      setLiveError(
        err.name === "NotAllowedError"
          ? "Camera permission was denied. Allow camera access in your browser and try again."
          : err.name === "NotFoundError"
            ? "No camera was found on this computer."
            : err.name === "NotReadableError"
              ? "The camera is being used by another application."
              : `Could not start the camera: ${err.message}`
      );
    }
  }

  // Kiosk mode: start the camera by itself, and keep the screen awake while it runs.
  const kioskTried = useRef(false);
  useEffect(() => {
    if (kiosk && page === "live" && backend === "online" && !liveOn && !kioskTried.current) {
      kioskTried.current = true;
      startCamera();
    }
    if (!kiosk) kioskTried.current = false;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [kiosk, page, backend, liveOn]);

  useEffect(() => {
    if (!liveOn || !("wakeLock" in navigator)) return undefined;
    let lock = null;
    let cancelled = false;
    const take = async () => {
      try {
        lock = await navigator.wakeLock.request("screen");
        if (cancelled) lock.release().catch(() => {});
      } catch { /* not allowed (low battery, background tab): ignore */ }
    };
    const onVisible = () => { if (document.visibilityState === "visible") take(); };
    take();
    document.addEventListener("visibilitychange", onVisible);
    return () => {
      cancelled = true;
      document.removeEventListener("visibilitychange", onVisible);
      if (lock) lock.release().catch(() => {});
    };
  }, [liveOn]);

  function enterKiosk() {
    setKiosk(true);
    try {
      const el = document.documentElement;
      if (el.requestFullscreen && !document.fullscreenElement) el.requestFullscreen().catch(() => {});
    } catch { /* fullscreen not available (for example iPhone): ignore */ }
  }

  function exitKiosk() {
    setKiosk(false);
    try {
      if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
      if (KIOSK_AT_START) window.history.replaceState(null, "", window.location.pathname);
    } catch { /* ignore */ }
  }

  // Turn the camera off when leaving the Live camera page or closing the app.
  useEffect(() => {
    if (page !== "live") stopCamera();
  }, [page, stopCamera]);

  useEffect(() => stopCamera, [stopCamera]);

  // ---- Register a person with the webcam ----------------------------------
  const [registerSource, setRegisterSource] = useState("upload"); // "upload" | "webcam"
  const [regCamOn, setRegCamOn] = useState(false);
  const [regCamBusy, setRegCamBusy] = useState(false);
  const [regCountdown, setRegCountdown] = useState(0);
  const regVideoRef = useRef(null);
  const regStreamRef = useRef(null);
  const regRunRef = useRef(0); // changes whenever a guided capture is cancelled
  const [regPose, setRegPose] = useState(-1); // index into REG_POSES while capturing
  const [regWarn, setRegWarn] = useState(""); // shown over the camera, e.g. "More than one person…"
  const regWarnRef = useRef(""); // same text, readable inside the capture loop

  function showRegWarn(text) {
    regWarnRef.current = text;
    setRegWarn(text);
  }

  const stopRegisterCamera = useCallback(() => {
    regRunRef.current += 1; // cancels a capture in progress
    regWarnRef.current = "";
    setRegWarn("");

    if (regStreamRef.current) {
      regStreamRef.current.getTracks().forEach((track) => track.stop());
      regStreamRef.current = null;
    }

    if (regVideoRef.current) {
      regVideoRef.current.srcObject = null;
    }

    setRegCamOn(false);
    setRegCountdown(0);
    setRegPose(-1);
  }, []);

  async function startRegisterCamera() {
    setError("");

    if (!navigator.mediaDevices?.getUserMedia) {
      setError(
        "This browser cannot use the camera. Use a recent Chrome, Edge or Firefox on localhost or HTTPS."
      );
      return;
    }

    setRegCamBusy(true);

    try {
      // A larger frame than the live page uses: registration photos are
      // stored, so more detail helps later matches.
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
        audio: false,
      });

      const video = regVideoRef.current;
      if (!video) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }

      regStreamRef.current = stream;
      video.srcObject = stream;
      await video.play();
      setRegCamOn(true);
    } catch (err) {
      stopRegisterCamera();
      setError(cameraErrorText(err));
    } finally {
      setRegCamBusy(false);
    }
  }

  // Take one picture from the running camera. Resolves to a File (or null).
  // `maxWidth` makes a smaller picture (for the quick "who is in view" checks).
  function grabRegisterFrame(maxWidth = 0) {
    const video = regVideoRef.current;

    if (!video || !video.videoWidth) return Promise.resolve(null);

    const scale = maxWidth && video.videoWidth > maxWidth ? maxWidth / video.videoWidth : 1;
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(video.videoWidth * scale);
    canvas.height = Math.round(video.videoHeight * scale);
    canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);

    return new Promise((resolve) =>
      canvas.toBlob(
        (blob) =>
          resolve(blob ? new File([blob], `webcam-${Date.now()}.jpg`, { type: "image/jpeg" }) : null),
        "image/jpeg",
        scale < 1 ? 0.75 : 0.92
      )
    );
  }

  const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  // Ask the backend whether a picture shows exactly one usable face.
  // Returns null when it cannot answer (then nothing is blocked).
  async function checkRegisterFile(file) {
    try {
      const form = new FormData();
      form.append("file", file);
      return await request("/register/check", { method: "POST", body: form });
    } catch {
      return null;
    }
  }

  // While the registration camera runs, keep watching for a second person.
  useEffect(() => {
    if (!regCamOn) return undefined;

    let stopped = false;
    let timer;

    const tick = async () => {
      const file = await grabRegisterFrame();
      if (file && !stopped) {
        const result = await checkRegisterFile(file);
        if (!stopped && result) {
          showRegWarn(result.status === "ok" ? "" : result.message);
        }
      }
      if (!stopped) timer = setTimeout(tick, 900);
    };

    tick();

    return () => {
      stopped = true;
      clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [regCamOn]);

  function clearRegistrationPhotos() {
    setRegPhotos((previous) => {
      previous.forEach((photo) => URL.revokeObjectURL(photo.url));
      return [];
    });
    if (registerInput.current) registerInput.current.value = "";
  }

  function removeRegisterPhoto(index) {
    setRegPhotos((previous) => {
      URL.revokeObjectURL(previous[index]?.url);
      return previous.filter((_, i) => i !== index);
    });
  }

  async function addRegisterPhotos(fileList) {
    const files = Array.from(fileList || []);
    if (files.length === 0) return;

    if (files.some((file) => !file.type.startsWith("image/"))) {
      setError("Please choose image files only.");
      return;
    }

    if (files.some((file) => file.size > 10 * 1024 * 1024)) {
      setError("Each image must be smaller than 10 MB.");
      return;
    }

    if (registerInput.current) registerInput.current.value = "";

    setError("");
    setNotice("Checking the photos…");

    // A photo with more than one person, no face, or poor light or focus is turned away with a message.
    const accepted = [];
    const rejected = [];
    const picked = files.slice(0, Math.max(0, MAX_PHOTOS - regPhotos.length));

    for (const file of picked) {
      const check = await checkRegisterFile(file);
      if (check && check.status !== "ok") {
        rejected.push(`${file.name}: ${check.message}`);
      } else {
        accepted.push(file);
      }
    }

    setNotice("");

    if (accepted.length > 0) {
      setRegPhotos((previous) => {
        const room = Math.max(0, MAX_PHOTOS - previous.length);
        const added = accepted.slice(0, room).map((file) => ({ file, url: URL.createObjectURL(file) }));
        return [...previous, ...added];
      });
    }

    if (rejected.length > 0) setError(rejected.join(" "));
  }

  // Guided capture: five photos, one pose each, with a 3-second countdown
  // before every picture. The camera turns off when all five are taken.
  async function startGuidedCapture() {
    if (regCountdown > 0 || regPose >= 0) return;

    setError("");
    clearRegistrationPhotos();
    const run = ++regRunRef.current;
    const alive = () => regRunRef.current === run;
    const taken = [];

    for (let pose = 0; pose < REG_POSES.length; pose += 1) {
      setRegPose(pose);

      let file = null;
      let firstTry = true;

      while (alive()) {
        for (let left = pose === 0 && firstTry ? 4 : 3; left > 0; left -= 1) {
          // The countdown waits while a second person is in the picture.
          while (regWarnRef.current) {
            setRegCountdown(0);
            await pause(400);
            if (!alive()) return;
          }

          setRegCountdown(left);
          await pause(1000);
          if (!alive()) return;
        }

        firstTry = false;
        setRegCountdown(0);
        file = await grabRegisterFrame();
        if (!alive()) return;
        if (!file) break;

        // Check the picture that was actually taken, then keep it or retake it.
        const check = await checkRegisterFile(file);
        if (!alive()) return;

        if (check && check.status !== "ok") {
          showRegWarn(check.message);
          await pause(1500);
          if (!alive()) return;
          continue;
        }

        break;
      }

      if (!alive()) return;

      if (!file) {
        setError("Could not take a photo from the camera. Check the camera and try again.");
        stopRegisterCamera();
        return;
      }

      taken.push({ file, url: URL.createObjectURL(file) });
      setRegPhotos([...taken]);
      await pause(400);
      if (!alive()) return;
    }

    setRegPose(-1);
    stopRegisterCamera();
  }

  function retakeRegisterPhotos() {
    clearRegistrationPhotos();
    startRegisterCamera();
  }

  function switchRegisterSource(next) {
    stopRegisterCamera();
    setError("");
    setRegisterSource(next);
  }

  // Turn the camera off when leaving the Register page or closing the app.
  useEffect(() => {
    if (page !== "register") stopRegisterCamera();
  }, [page, stopRegisterCamera]);

  useEffect(() => stopRegisterCamera, [stopRegisterCamera]);

  // ---- Attendance --------------------------------------------------------
  const [attendanceDay, setAttendanceDay] = useState(todayString);
  const [attendance, setAttendance] = useState(null);
  const [attendanceLoading, setAttendanceLoading] = useState(false);
  // "local" = this computer's own record; "cloud" = merged from all computers, as the cloud has it
  const [attendanceSource, setAttendanceSource] = useState("local");
  const [cloudAttendanceNote, setCloudAttendanceNote] = useState("");

  const loadAttendance = useCallback(async (day, source = "local") => {
    setAttendanceLoading(true);

    try {
      if (source === "cloud") {
        const data = await request(`/sync/cloud-attendance?day=${encodeURIComponent(day)}`);
        if (data.available === false) {
          setAttendance(null);
          setCloudAttendanceNote(
            data.reason === "update_cloud" ? "The cloud service needs the latest update to show attendance."
            : data.reason === "offline" ? "The cloud cannot be reached right now (is Docker running?). Showing nothing."
            : data.reason === "not_configured" ? "This computer is not connected to a cloud."
            : data.message || "The cloud attendance is not available.");
        } else {
          setCloudAttendanceNote("");
          setAttendance(data);
        }
      } else {
        setCloudAttendanceNote("");
        setAttendance(await request(`/attendance?day=${encodeURIComponent(day)}`));
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setAttendanceLoading(false);
    }
  }, []);

  useEffect(() => {
    if (page !== "attendance" || !attendanceDay) return undefined;

    loadAttendance(attendanceDay, attendanceSource);

    // Keep today's list fresh while the page is open.
    if (attendanceDay !== todayString()) return undefined;
    const timer = setInterval(() => loadAttendance(attendanceDay, attendanceSource), attendanceSource === "cloud" ? 30000 : 10000);
    return () => clearInterval(timer);
  }, [page, attendanceDay, attendanceSource, loadAttendance]);

  const checkBackend = useCallback(async () => {
    setBackend("checking");

    try {
      const data = await request("/health");
      setHealth(data);
      setBackend("online");
    } catch (err) {
      setHealth(null);
      setBackend("offline");
      setError(err.message);
    }
  }, []);

  const loadPeople = useCallback(async () => {
    setLoadingPeople(true);

    try {
      const data = await request("/registered");
      setPeople(Array.isArray(data) ? data : data.identities || []);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoadingPeople(false);
    }
  }, []);

  useEffect(() => {
    checkBackend();
    loadPeople();
  }, [checkBackend, loadPeople]);

  function chooseImage(file, mode) {
    if (!file) return;

    if (!file.type.startsWith("image/")) {
      setError("Please choose an image file.");
      return;
    }

    if (file.size > 10 * 1024 * 1024) {
      setError("The image must be smaller than 10 MB.");
      return;
    }

    setError("");
    setNotice("");

    const preview = URL.createObjectURL(file);

    if (mode === "recognize") {
      if (recognitionPreview) {
        URL.revokeObjectURL(recognitionPreview);
      }
      setRecognitionFile(file);
      setRecognitionPreview(preview);
      setRecognitionResult(null);
      // Allow the same file to be selected again.
      if (recognizeInput.current) {
        recognizeInput.current.value = "";
      }
    }

    else {
      URL.revokeObjectURL(preview); // registration photos go through addRegisterPhotos
    }
  }
  
  function startNewRecognition() {
    if (recognitionPreview) {
      URL.revokeObjectURL(recognitionPreview);
    }

    setRecognitionFile(null);
    setRecognitionPreview("");
    setRecognitionResult(null);
    setError("");
    setNotice("");

    if (recognizeInput.current) {
      recognizeInput.current.value = "";
    }
  }

  function keepImageAndTryAgain() {
    // Keep the selected image and clear the previous result.
    setRecognitionResult(null);
    setError("");
    setNotice("");
  }


  async function recognizeFace(event) {
    event.preventDefault();
    if (!recognitionFile) {
      setError("Please upload an image first.");
      return;
    }

    setBusy(true);
    setError("");
    setNotice("");
    setRecognitionResult(null);

    try {
      const form = new FormData();
      form.append("file", recognitionFile);

      const data = await request(
        `/compare-galleries?threshold=${encodeURIComponent(threshold)}&mode=${encodeURIComponent(galleryMode)}`,
        { method: "POST", body: form }
      );

      setRecognitionResult(data);
      setHistory((previous) => [
        {
          id: Date.now(),
          time: new Date().toLocaleString(),
          filename: recognitionFile.name,
          mode: galleryMode,
          data,
        },
        ...previous,
      ]);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function registerPerson(event) {
    event.preventDefault();

    const name = personName.trim();
    if (!name || regPhotos.length === 0) {
      setError("Enter a person's name and add at least one photo.");
      return;
    }

    setBusy(true);
    setError("");
    setNotice("");

    try {
      const form = new FormData();
      regPhotos.forEach((photo) => form.append("files", photo.file));

      const data = await request(
        `/register?name=${encodeURIComponent(name)}&address=${encodeURIComponent(personAddress.trim())}&remarks=${encodeURIComponent(personRemarks.trim())}`,
        { method: "POST", body: form }
      );

      setNotice(data.message || `${name} was registered successfully.`);
      setPersonName("");
      setPersonAddress("");
      setPersonRemarks("");
      clearRegistrationPhotos();

      await loadPeople();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  // ---- Edit a person's address / remarks ------------------------------------
  const [editingId, setEditingId] = useState("");
  const [editAddress, setEditAddress] = useState("");
  const [editRemarks, setEditRemarks] = useState("");

  function startEdit(person) {
    setEditingId(person.id || person.person_id);
    setEditAddress(person.address || "");
    setEditRemarks(person.remarks || "");
  }

  async function saveEdit() {
    setError("");
    setNotice("");

    try {
      const data = await request(
        `/registered/${encodeURIComponent(editingId)}?address=${encodeURIComponent(editAddress.trim())}&remarks=${encodeURIComponent(editRemarks.trim())}`,
        { method: "PATCH" }
      );
      setNotice(data.message || "Details saved.");
      setEditingId("");
      await loadPeople();
    } catch (err) {
      setError(err.message);
    }
  }

  // ---- Spoof-attempt log ----------------------------------------------------
  const [spoofLog, setSpoofLog] = useState(null);

  useEffect(() => {
    if (page !== "security") return undefined;
    let cancelled = false;

    async function load() {
      try {
        const data = await request("/spoof-attempts?limit=200");
        if (!cancelled) setSpoofLog(data);
      } catch (err) {
        if (!cancelled) setError(err.message);
      }
    }

    load();
    const timer = setInterval(load, 10000);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [page]);

  async function deletePerson(person) {
    const id = person.id || person.person_id;
    if (!id) {
      setError("This record has no person ID, so it cannot be deleted.");
      return;
    }

    if (!window.confirm(`Remove ${person.name || "this person"} from the registry?`)) {
      return;
    }

    setError("");
    setNotice("");

    try {
      const data = await request(
        `/registered/${encodeURIComponent(id)}`,
        { method: "DELETE" }
      );
      setNotice(data.message || "Person removed from the registry.");
      await loadPeople();
    } catch (err) {
      setError(err.message);
    }
  }

  const navItems = [
    { id: "dashboard", icon: "▦", label: "Overview" },
    { id: "recognize", icon: "◎", label: "Face recognition" },
    { id: "live", icon: "◉", label: "Live camera" },
    { id: "attendance", icon: "▤", label: "Attendance" },
    { id: "register", icon: "＋", label: "Register a person" },
    { id: "security", icon: "⚠", label: "Spoof attempts" },
    { id: "people", icon: "♙", label: "Registered people" },
    { id: "history", icon: "◷", label: "Recent activity" },
    { id: "system", icon: "⚙", label: "System & cloud" },
  ];

  const resultStatus = recognitionResult?.status;
  const resultIsKnown = resultStatus === "recognized";
  const resultIsUnknown = resultStatus === "unknown";
  const resultHasNoFace = resultStatus === "no_face";

  // ---- Cloud sync status ----------------------------------------------------
  const [syncStatus, setSyncStatus] = useState(null);
  const [syncBusy, setSyncBusy] = useState(false);
  const [verifyBusy, setVerifyBusy] = useState(false);
  const [verifyResult, setVerifyResult] = useState(null);
  const [cloudStats, setCloudStats] = useState(null);
  const [editingPlace, setEditingPlace] = useState(false);
  const [editBranch, setEditBranch] = useState("");
  const [editPlace, setEditPlace] = useState("");

  function startEditPlace() {
    setEditBranch(syncStatus?.branch || "");
    setEditPlace(syncStatus?.computer_address || "");
    setEditingPlace(true);
  }

  async function savePlace() {
    setError("");
    try {
      await request(
        `/computer?branch=${encodeURIComponent(editBranch.trim())}&address=${encodeURIComponent(editPlace.trim())}`,
        { method: "PATCH" }
      );
      setNotice("Branch and address saved.");
      setEditingPlace(false);
      setSyncStatus(await request("/sync/status"));
      loadCloudStats();
    } catch (err) {
      setError(err.message);
    }
  }

  async function loadCloudStats() {
    try {
      setCloudStats(await request("/sync/cloud-stats"));
    } catch {
      setCloudStats(null);
    }
  }

  // Refresh the cloud numbers when the Overview is opened and every minute.
  useEffect(() => {
    if (backend !== "online" || (page !== "dashboard" && page !== "system") || !syncStatus?.configured) return undefined;
    loadCloudStats();
    const timer = setInterval(loadCloudStats, 20000);
    return () => clearInterval(timer);
  }, [backend, page, syncStatus?.configured]);

  useEffect(() => {
    if (backend !== "online") return undefined;
    let cancelled = false;

    async function poll() {
      try {
        const data = await request("/sync/status");
        if (!cancelled) {
          setSyncStatus(data);
          // When the cloud cannot be reached, do not keep showing its old numbers as current.
          if (data.configured && data.online === false) setCloudStats({ available: false, reason: "offline" });
        }
      } catch {
        /* the API status indicator already shows problems */
      }
    }

    poll();
    const timer = setInterval(poll, 10000);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [backend]);

  async function syncNow() {
    setSyncBusy(true);
    try {
      setSyncStatus(await request("/sync/now", { method: "POST" }));
      loadCloudStats();
    } catch (err) {
      setError(err.message);
    } finally {
      setSyncBusy(false);
    }
  }

  async function runVerify() {
    setVerifyBusy(true);
    try {
      setVerifyResult(await request("/sync/verify"));
    } catch (err) {
      setError(err.message);
    } finally {
      setVerifyBusy(false);
    }
  }

  const waiting = (syncStatus?.pending_sightings ?? 0) + (syncStatus?.pending_people ?? 0);
  const syncText = !syncStatus
    ? "—"
    : !syncStatus.configured
      ? "Not set up (local only)"
      : syncStatus.online === false
        ? "Offline"
        : syncStatus.last_error
          ? "Problem"
          : syncStatus.last_success
            ? "Online"
            : "Connecting…";
  const syncClass = !syncStatus?.configured
    ? "checking"
    : syncStatus.online === false || syncStatus.last_error
      ? "offline"
      : "online";

  const liveStatus = liveResult?.status;
  const liveSpoof = liveResult?.liveness?.status === "spoof";
  // A photo or phone screen is never shown as a recognised person.
  const liveKnown = liveStatus === "recognized" && !liveSpoof;
  const livePoor = liveStatus === "poor_quality";
  const liveCrowd = liveResult?.people > 1 && liveStatus !== "no_face";
  const lastCrowdSpoken = useRef(0);
  const liveGreeting = liveKnown ? liveResult.remarks || `Welcome, ${liveResult.identity}` : "";

  // Say the hint out loud when the live result changes.
  useEffect(() => {
    if (!liveOn || !liveResult) return;
    const idle = idleState.current;
    if (liveStatus === "no_face") {
      // An empty room is silent. Only if someone stepped up and walked away
      // without finishing is it said once.
      if (idle.hadFace) {
        idle.hadFace = false;
        speak("No face in view. Move into the camera view.");
      }
      return;
    }
    // Someone is in front of the camera and has not finished yet.
    idle.hadFace = livePoor || liveSpoof;
    if (livePoor) speak(liveResult.message);
    else if (liveSpoof) speak("Please show your real face to the camera.");
    else if (liveCrowd && Date.now() - lastCrowdSpoken.current > 10000) {
      lastCrowdSpoken.current = Date.now();
      speak("More than one person in view. Please come one at a time.");
    } else if (liveKnown) {
      // Greet each person once every 5 minutes, not on every camera frame.
      const key = liveResult.registered_id || liveResult.identity;
      const now = Date.now();
      if (now - (lastGreeted.current[key] || 0) > GREETING_GAP_MS) {
        lastGreeted.current[key] = now;
        speak(spokenGreeting(liveResult.identity, (liveResult.remarks || "").trim()));
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [liveResult]);
  const liveBox =
    liveOn && liveFrame && Array.isArray(liveResult?.bbox) && liveResult.bbox.length === 4
      ? {
          left: `${(liveResult.bbox[0] / liveFrame.w) * 100}%`,
          top: `${(liveResult.bbox[1] / liveFrame.h) * 100}%`,
          width: `${((liveResult.bbox[2] - liveResult.bbox[0]) / liveFrame.w) * 100}%`,
          height: `${((liveResult.bbox[3] - liveResult.bbox[1]) / liveFrame.h) * 100}%`,
        }
      : null;

  function goTo(id) {
    setPage(id);
    setError("");
    setNotice("");
  }

  return (
    <div className={`app-shell${kiosk ? " kiosk" : ""}`}>
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">F</div>
          <div>
            <div className="brand-name">Facial<span>IQ</span></div>
            <div className="brand-subtitle">ARCFACE RECOGNITION</div>
          </div>
        </div>

        <div className="side-label">WORKSPACE</div>
        <nav className="navigation">
          {navItems.map((item) => (
            <button
              key={item.id}
              className={`nav-item ${page === item.id ? "active" : ""}`}
              onClick={() => goTo(item.id)}
            >
              <Icon>{item.icon}</Icon>
              <span>{item.label}</span>
              {item.id === "people" && people.length > 0 && (
                <span className="nav-count">{people.length}</span>
              )}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="model-card">
            <div className="model-icon">✳</div>
            <div>
              <strong>ArcFace engine</strong>
              <span>InsightFace · buffalo_l</span>
            </div>
          </div>
          <div className="sidebar-footer">LOCAL WORKSPACE · V1.0</div>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumb">
            Workspace <span>/</span>{" "}
            {navItems.find((item) => item.id === page)?.label}
          </div>
          <div className="topbar-right">
            <span className={`status-dot ${backend}`} />
            <span className="backend-label">
              API {backend === "online" ? "connected" : backend === "checking" ? "checking" : "offline"}
            </span>
            <button className="icon-button" title="Refresh backend status" onClick={checkBackend}>
              ↻
            </button>
            {syncStatus?.configured && (
              <span
                className="sync-chip"
                title={syncStatus.last_error || (syncStatus.last_success ? `Last sync ${new Date(syncStatus.last_success).toLocaleTimeString()}` : "")}
              >
                <span className={`status-dot ${syncClass}`} />
                Cloud {syncText.toLowerCase()}
                {waiting > 0 && ` · ${waiting} waiting`}
              </span>
            )}
          </div>
        </header>

        <div className="page-content">
          {error && (
            <div className="alert alert-error">
              <span>!</span><div>{error}</div>
              <button onClick={() => setError("")}>×</button>
            </div>
          )}

          {notice && (
            <div className="alert alert-success">
              <span>✓</span><div>{notice}</div>
              <button onClick={() => setNotice("")}>×</button>
            </div>
          )}

          {page === "dashboard" && (
            <>
              <section className="page-heading">
                <div>
                  <div className="eyebrow">YOUR WORKSPACE</div>
                  <h1>Recognition overview</h1>
                  <p>Manage identities and recognize faces with your local ArcFace engine.</p>
                </div>
                <button className="primary-button" onClick={() => goTo("recognize")}>
                  <span>＋</span> New recognition
                </button>
              </section>

              <section className="stats-grid">
                <div className="stat-card">
                  <div className="stat-top"><span>Registered people</span><span className="stat-icon purple">♙</span></div>
                  <div className="stat-number">{people.length}</div>
                  <div className="stat-note">In your local registry</div>
                </div>
                <div className="stat-card">
                  <div className="stat-top"><span>Recognition checks</span><span className="stat-icon blue">◎</span></div>
                  <div className="stat-number">{history.length}</div>
                  <div className="stat-note">This browser session</div>
                </div>
                <div className="stat-card">
                  <div className="stat-top"><span>API status</span><span className="stat-icon green">⌁</span></div>
                  <div className="stat-number status-number">{backend === "online" ? "Online" : backend === "checking" ? "Checking" : "Offline"}</div>
                  <div className="stat-note">{health?.model || "ArcFace recognition API"}</div>
                </div>
              </section>

              <section className="content-grid">
                <div className="panel welcome-panel">
                  <div className="panel-heading">
                    <div><div className="eyebrow">GET STARTED</div><h2>What would you like to do?</h2></div>
                  </div>
                  <div className="action-list">
                    <button className="action-row" onClick={() => goTo("recognize")}>
                      <div className="action-icon purple">◎</div>
                      <div className="action-copy"><strong>Recognize a face</strong><span>Upload a photo and identify a face.</span></div>
                      <span className="action-arrow">→</span>
                    </button>
                    <button className="action-row" onClick={() => goTo("register")}>
                      <div className="action-icon blue">＋</div>
                      <div className="action-copy"><strong>Register a person</strong><span>Add a person to your local registry.</span></div>
                      <span className="action-arrow">→</span>
                    </button>
                    <button className="action-row" onClick={() => goTo("people")}>
                      <div className="action-icon green">♙</div>
                      <div className="action-copy"><strong>Manage identities</strong><span>View or remove registered people.</span></div>
                      <span className="action-arrow">→</span>
                    </button>
                  </div>
                </div>

                <div className="panel system-panel">
                  <div className="panel-heading"><div><div className="eyebrow">SYSTEM</div><h2>Status</h2></div><span className={`pill ${backend}`}>{backend}</span></div>
                  <div className="system-row"><span>Registered people</span><strong>{health?.registered_count ?? "—"}</strong></div>
                  {health?.home_branch ? <div className="system-row"><span>Branch: {health.home_branch}</span><strong>{health.branch_people ?? 0} / {health.branch_capacity}</strong></div> : null}
                  <div className="system-row"><span>Cloud sync</span><strong>{syncText}</strong></div>
                  <div className="system-row"><span>Waiting to upload</span><strong>{waiting === 0 ? "Nothing" : `${waiting} items`}</strong></div>
                  <button className="secondary-button full-button" onClick={() => goTo("system")}>System details →</button>
                </div>
              </section>

              <section className="panel activity-panel">
                <div className="panel-heading">
                  <div><div className="eyebrow">LATEST</div><h2>Recent recognition</h2></div>
                  <button className="text-button" onClick={() => goTo("history")}>View activity →</button>
                </div>
                {history.length === 0 ? (
                  <div className="empty-state compact-empty"><div className="empty-icon">◷</div><strong>No recognition checks yet</strong><span>Your latest checks will appear here.</span></div>
                ) : (
                  <div className="table-wrap"><table><thead><tr><th>Image</th><th>Result</th><th>Similarity</th><th>Time</th></tr></thead><tbody>
                    {history.slice(0, 5).map((item) => <tr key={item.id}><td>{item.filename}</td><td>{item.data.identity || item.data.status || "Complete"}</td><td>{typeof item.data.similarity === "number" ? item.data.similarity.toFixed(4) : "—"}</td><td>{item.time}</td></tr>)}
                  </tbody></table></div>
                )}
              </section>
            </>
          )}

          {page === "system" && (
            <>
              <section className="page-heading">
                <div>
                  <div className="eyebrow">YOUR WORKSPACE</div>
                  <h1>System, local &amp; cloud</h1>
                  <p>Three parts, kept apart: the recognition engine, the data on this computer, and the cloud connection.</p>
                </div>
              </section>
              <section className="system-page">
                <div className="panel system-panel">
                  <div className="panel-heading"><div><div className="eyebrow">SYSTEM</div><h2>Recognition engine</h2></div><span className={`pill ${backend}`}>{backend}</span></div>
                  <div className="system-row"><span>API endpoint</span><strong>{API.startsWith("/") ? `${window.location.host}${API}` : API.replace(/^https?:\/\//, "")}</strong></div>
                  <div className="system-row"><span>Recognition model</span><strong>{health?.model || "buffalo_l"}</strong></div>
                  <div className="system-row"><span>Execution provider</span><strong>{health?.provider || "CPU"}</strong></div>
                  <div className="system-row"><span>Dataset gallery</span><strong>{health?.gallery_size ?? "—"}</strong></div>
                  <div className="system-row"><span>Search index</span><strong>{health?.vector_index || "—"}</strong></div>
                  <button className="secondary-button full-button" onClick={checkBackend}>↻ Refresh status</button>
                </div>
                <div className="panel system-panel">
                  <div className="panel-heading"><div><div className="eyebrow">LOCAL</div><h2>This computer</h2></div></div>
                  <div className="system-row"><span>Registered people (this site)</span><strong>{health?.registered_count ?? "—"}</strong></div>
                  {health?.home_branch ? <div className="system-row"><span>Branch: {health.home_branch}</span><strong>{health.branch_people ?? 0} / {health.branch_capacity}</strong></div> : null}
                  <div className="system-row"><span>Visitors kept here</span><strong>{health?.visitors ?? "—"} / {health?.visitor_capacity ?? "—"}</strong></div>
                  {syncStatus && (
                    <>
                      {editingPlace ? (
                        <div className="place-edit">
                          <label htmlFor="place-branch">This computer's branch</label>
                          <input id="place-branch" className="text-input" value={editBranch} onChange={(e) => setEditBranch(e.target.value)} maxLength={200} placeholder="e.g. Kandy Branch" />
                          <label htmlFor="place-address">Address of this computer</label>
                          <input id="place-address" className="text-input" value={editPlace} onChange={(e) => setEditPlace(e.target.value)} maxLength={300} placeholder="e.g. 5 Temple St, Kandy" />
                          <div className="place-buttons">
                            <button type="button" className="primary-button" onClick={savePlace}>Save</button>
                            <button type="button" className="secondary-button" onClick={() => setEditingPlace(false)}>Cancel</button>
                          </div>
                        </div>
                      ) : (
                        <>
                          <div className="system-row"><span>This computer's branch</span><strong>{syncStatus.branch || "Not set"}</strong></div>
                          <div className="system-row"><span>Address of this computer</span><strong>{syncStatus.computer_address || "Not set"}</strong></div>
                          <button type="button" className="secondary-button full-button" onClick={startEditPlace}>✎ Edit branch and address</button>
                        </>
                      )}
                    </>
                  )}
                </div>
                <div className="panel system-panel">
                  <div className="panel-heading"><div><div className="eyebrow">CLOUD</div><h2>Cloud connection</h2></div></div>
                  <div className="system-row"><span>Cloud sync</span><strong>{syncText}</strong></div>
                  <div className="system-row"><span>Site</span><strong>{health?.site_id || "—"}</strong></div>
                  {!syncStatus?.configured && <div className="system-row"><span>Status</span><strong>Cloud sync is not set up on this computer</strong></div>}
                  {syncStatus?.configured && (
                    <>
                      <div className="system-row"><span>Waiting to upload</span><strong>{waiting === 0 ? "Nothing" : `${syncStatus.pending_sightings} sightings · ${syncStatus.pending_people} people`}</strong></div>
                      <div className="system-row"><span>People in the cloud</span><strong>{!cloudStats ? "—" : !cloudStats.available ? (cloudStats.reason === "update_cloud" ? "Update the cloud service to see this" : cloudStats.reason === "offline" ? "Cloud not reachable" : "Not available") : `${cloudStats.cloud_people}${cloudStats.people_match ? " ✓ same as this computer" : ` (this computer: ${cloudStats.local_people})`}`}</strong></div>
                      {cloudStats?.available && cloudStats.cloud_people_seen_today != null && <div className="system-row"><span>People seen today (all computers)</span><strong>{cloudStats.cloud_people_seen_today}</strong></div>}
                      {cloudStats?.available && cloudStats.cloud_people_seen_total != null && <div className="system-row"><span>People with attendance (all days)</span><strong>{cloudStats.cloud_people_seen_total}</strong></div>}
                      {cloudStats?.available && <div className="system-row"><span>Computers connected to the cloud</span><strong>{cloudStats.cloud_devices ?? "—"}</strong></div>}
                      {cloudStats?.available && (cloudStats.cloud_computers || []).map((c) => (
                        <div className="system-row sub-row" key={c.name}><span>{c.name}{c.this_one ? " (this computer)" : ""}</span><strong>{`${c.branch || "Branch not set"}${c.address ? ` · ${c.address}` : ""} · ${c.online ? "● active now" : c.last_seen ? `last seen ${new Date(c.last_seen).toLocaleString()}` : "never connected"}`}</strong></div>
                      ))}
                      <div className="system-row"><span>Last successful sync</span><strong>{syncStatus.last_success ? new Date(syncStatus.last_success).toLocaleString() : "Never"}</strong></div>
                      {syncStatus.last_error && <div className="system-row"><span>Last problem</span><strong>{syncStatus.last_error}</strong></div>}
                      {syncStatus.clock_warning && <div className="system-row"><span>Clock</span><strong>This computer's clock is off by {Math.round(syncStatus.clock_skew_seconds / 60)} min. Fix it so times are right.</strong></div>}
                      {syncStatus.conflicts > 0 && <div className="system-row"><span>Conflicts</span><strong>{syncStatus.conflicts} people need a look</strong></div>}
                      <button className="secondary-button full-button" onClick={syncNow} disabled={syncBusy}>{syncBusy ? "Syncing…" : "⇅ Sync now"}</button>
                      <button className="secondary-button full-button" onClick={runVerify} disabled={verifyBusy}>{verifyBusy ? "Checking…" : "✓ Run cloud check"}</button>
                      {verifyResult && (
                        <div className="verify-box">
                          <div className={`verify-summary ${verifyResult.ok ? "good" : "bad"}`}>{verifyResult.ok ? "Everything required is working" : "Something needs attention"}</div>
                          {verifyResult.checks.map((c) => (
                            <div className="verify-row" key={c.name}>
                              <span className={`verify-mark ${c.ok ? "good" : c.required ? "bad" : "info"}`}>{c.ok ? "✓" : c.required ? "✗" : "i"}</span>
                              <div><strong>{c.name}</strong><span>{c.detail}</span></div>
                            </div>
                          ))}
                        </div>
                      )}
                    </>
                  )}
                </div>
              </section>
            </>
          )}

          {page === "recognize" && (
            <>
              <section className="page-heading">
                <div><div className="eyebrow">ARCFACE ENGINE</div><h1>Face recognition</h1><p>Upload an image to compare its detected face against your recognition galleries.</p></div>
              </section>
              <section className="recognition-layout">
                <form className="panel form-panel" onSubmit={recognizeFace}>
                  <div className="panel-heading"><div><h2>Input image</h2><p>Use a clear, well-lit photo with a visible face.</p></div></div>
                  <input ref={recognizeInput} className="hidden-input" type="file" accept="image/*" onChange={(e) => chooseImage(e.target.files?.[0], "recognize")} />
                  <button type="button" className={`upload-zone ${recognitionPreview ? "has-preview" : ""}`} onClick={() => recognizeInput.current?.click()}>
                    {recognitionPreview ? <img src={recognitionPreview} alt="Selected recognition input" /> : <><span className="upload-icon">↑</span><strong>Choose an image</strong><span>Click to browse your computer</span><small>JPG, PNG, WEBP · Maximum 10 MB</small></>}
                  </button>
                  {recognitionFile && <div className="file-selected">✓ {recognitionFile.name}</div>}
                  <div className="field-group">
                    <div className="field-label"><label>Compare against</label></div>
                    <div className="mode-toggle" role="radiogroup" aria-label="Gallery to compare against">
                      {[
                        { id: "registered", label: "Registered people" },
                        { id: "lfw", label: "Dataset (LFW)" },
                        { id: "both", label: "Both" },
                      ].map((option) => (
                        <button
                          key={option.id}
                          type="button"
                          role="radio"
                          aria-checked={galleryMode === option.id}
                          className={`mode-option ${galleryMode === option.id ? "active" : ""}`}
                          onClick={() => { setGalleryMode(option.id); setRecognitionResult(null); }}
                        >
                          {option.label}
                        </button>
                      ))}
                    </div>
                  </div>
                  <div className="field-group">
                    <div className="field-label"><label htmlFor="threshold">Similarity threshold</label><strong>{Number(threshold).toFixed(2)}</strong></div>
                    <input id="threshold" type="range" min="0.2" max="0.8" step="0.01" value={threshold} onChange={(e) => setThreshold(Number(e.target.value))} />
                    <div className="range-labels"><span>0.20 · More permissive</span><span>0.80 · More strict</span></div>
                    <p className="field-help">A higher threshold makes acceptance stricter. The best value should be calibrated for your use case.</p>
                  </div>
                  <button className="primary-button full-button" disabled={busy || backend !== "online" || !recognitionFile}>
                    {busy ? "Processing image…" : "◎  Recognize face"}
                  </button>
                </form>

                <div className="panel result-panel">
                  <div className="panel-heading"><div><h2>Recognition result</h2><p>The API response will appear here.</p></div></div>
                  {!recognitionResult ? (
                    <div className="empty-state result-empty"><div className="empty-icon">◎</div><strong>Waiting for an image</strong><span>Upload a photo and run recognition to see the result.</span></div>
                  ) : (
                    <div className="result-content">
                      <div className={`result-banner ${resultIsKnown ? "known" : resultIsUnknown ? "unknown" : "neutral"}`}>
                        <span className="result-symbol">{resultIsKnown ? "✓" : resultIsUnknown ? "?" : "!"}</span>
                        <div><strong>{resultIsKnown ? "Face recognized" : resultIsUnknown ? "Unknown identity" : resultHasNoFace ? "No face detected" : "Recognition complete"}</strong><span>{resultIsKnown ? "A matching identity was returned by the API." : resultIsUnknown ? "No accepted identity was returned." : "Review the details below."}</span></div>
                      </div>
                      <div className="result-identity"><span>IDENTITY</span><strong>{recognitionResult.identity || "Not identified"}</strong></div>
                      <div className="result-metrics">
                        <div><span>Similarity</span><strong>{typeof recognitionResult.similarity === "number" ? recognitionResult.similarity.toFixed(4) : "—"}</strong></div>
                        <div><span>Detection score</span><strong>{typeof recognitionResult.detection_score === "number" ? recognitionResult.detection_score.toFixed(4) : "—"}</strong></div>
                        <div><span>Faces detected</span><strong>{recognitionResult.face_count ?? "—"}</strong></div>
                        <div><span>Match source</span><strong>{recognitionResult.source || "—"}</strong></div>
                      </div>
                      {Array.isArray(recognitionResult.candidates) && recognitionResult.candidates.length > 0 && (
                        <div className="candidates">
                          <div className="candidates-title">Top matches ({recognitionResult.mode})</div>
                          <div className="table-wrap"><table><thead><tr><th>#</th><th>Identity</th><th>Source</th><th>Similarity</th><th>Result</th></tr></thead><tbody>
                            {recognitionResult.candidates.map((c, i) => (
                              <tr key={`${c.source}-${c.identity}-${i}`}>
                                <td>{i + 1}</td>
                                <td>{c.identity}</td>
                                <td><span className={`pill ${c.source === "registered" ? "online" : "checking"}`}>{c.source === "lfw" ? "dataset" : c.source}</span></td>
                                <td>{c.similarity.toFixed(4)}</td>
                                <td>{c.accepted ? "Accepted" : "Below threshold"}</td>
                              </tr>
                            ))}
                          </tbody></table></div>
                        </div>
                      )}
                      <details className="raw-details"><summary>View full API response</summary><pre>{JSON.stringify(recognitionResult, null, 2)}</pre></details>
                      <div className="result-actions" style={{ display: "flex", gap: "10px", flexWrap: "wrap", marginTop: "18px", }} > <button type="button" className="secondary-button" onClick={keepImageAndTryAgain} > ↻ Keep Image &amp; Try Again </button> <button type="button" className="primary-button" onClick={startNewRecognition} > ← Recognize Another Image </button> </div>
                    </div>
                  )}
                </div>
              </section>
            </>
          )}

          {page === "live" && (
            <>
              <section className="page-heading">
                <div>
                  <div className="eyebrow">ARCFACE ENGINE</div>
                  <h1>Live camera</h1>
                  <p>Recognize faces from your webcam. A frame is checked about every {LIVE_INTERVAL_MS / 1000} seconds.</p>
                </div>
              </section>

              <section className="recognition-layout">
                <div className="panel form-panel">
                  <div className="panel-heading">
                    <div><h2>Camera</h2><p>Only the closest face in view is identified. Please come one at a time.</p></div>
                    {liveOn && <span className="pill online">● Live</span>}
                  </div>

                  {kiosk && (
                    <button type="button" className="kiosk-exit" onClick={exitKiosk}>✕ Exit kiosk</button>
                  )}
                  {kiosk && liveError && <div className="kiosk-error" role="alert">{liveError}</div>}
                  <div
                    className="live-stage"
                    style={liveOn && liveFrame && liveFrame.w && liveFrame.h ? {
                      aspectRatio: `${liveFrame.w} / ${liveFrame.h}`,
                      width: `min(100%, calc(${kiosk ? 88 : 68}vh * ${liveFrame.w / liveFrame.h}))`,
                      margin: "0 auto",
                    } : undefined}
                  >
                    <video
                      ref={videoRef}
                      className="live-video"
                      playsInline
                      muted
                      style={{ display: liveOn ? "block" : "none" }}
                    />
                    {!liveOn && (
                      <div className="live-placeholder">
                        <span className="upload-icon">◉</span>
                        <strong>Camera is off</strong>
                        <span>Press Start camera and allow access when your browser asks.</span>
                      </div>
                    )}
                    {liveOn && livePoor && (
                      <div className="quality-hint" role="status">
                        <span className="quality-icon">
                          {{ too_small: "↔", turned: "↻", too_dark: "☾", too_bright: "☀", too_blurry: "≋", low_confidence: "◌" }[liveResult.quality?.reason] || "◌"}
                        </span>
                        <strong>{liveResult.message}</strong>
                      </div>
                    )}
                    {liveOn && liveStatus === "no_face" && (
                      <div className="ready-hint" role="status">
                        <strong>Ready. Step up to mark attendance.</strong>
                      </div>
                    )}
                    {liveOn && liveCrowd && (
                      <div className="crowd-hint" role="status">
                        <strong>⚠ {liveResult.people} people in view</strong>
                        <span>Only the closest person is identified and marked. Please come one at a time.</span>
                      </div>
                    )}
                    {liveBox && (
                      <div className={`live-box ${liveSpoof ? "spoof" : liveKnown ? "known" : "unknown"}`} style={liveBox}>
                        <span className="live-label">
                          {liveSpoof ? "⚠ Fake person" : livePoor ? "" : liveKnown ? `${liveResult.person_number ? `#${liveResult.person_number} ` : ""}${liveResult.identity}` : "Unknown"}
                          {typeof liveResult.similarity === "number" && !liveSpoof && ` · ${liveResult.similarity.toFixed(2)}`}
                        </span>
                      </div>
                    )}
                  </div>

                  <div className="field-group">
                    <div className="field-label"><label>Compare against</label></div>
                    <GalleryToggle value={galleryMode} onChange={setGalleryMode} />
                  </div>

                  <div className="field-group">
                    <div className="field-label"><label htmlFor="live-threshold">Similarity threshold</label><strong>{Number(threshold).toFixed(2)}</strong></div>
                    <input id="live-threshold" type="range" min="0.2" max="0.8" step="0.01" value={threshold} onChange={(e) => setThreshold(Number(e.target.value))} />
                    <div className="range-labels"><span>0.20 · More permissive</span><span>0.80 · More strict</span></div>
                  </div>

                  <label className="check-row">
                    <input
                      type="checkbox"
                      checked={voiceOn}
                      onChange={(e) => {
                        setVoiceOn(e.target.checked);
                        try { localStorage.setItem("voiceOn", e.target.checked ? "1" : "0"); } catch { /* ignore */ }
                        if (!e.target.checked && "speechSynthesis" in window) window.speechSynthesis.cancel();
                      }}
                    />
                    <span>
                      <strong>Voice hints</strong>
                      <small>Speaks what to fix (move closer, too dark...) and greets recognised people.</small>
                    </span>
                  </label>

                  {voiceOn && voices.length > 0 && (
                    <div className="voice-pick">
                      <label htmlFor="voice-select">Voice</label>
                      <select
                        id="voice-select"
                        value={voiceName}
                        onChange={(e) => {
                          setVoiceName(e.target.value);
                          try { localStorage.setItem("voiceName", e.target.value); } catch { /* ignore */ }
                          lastSpoken.current = { text: "", at: 0 };
                          window.speechSynthesis.cancel();
                          const t = new SpeechSynthesisUtterance("Anna, authorized");
                          const v = e.target.value ? voices.find((x) => x.name === e.target.value) : autoVoice();
                          if (v) t.voice = v;
                          t.pitch = 1.3; t.rate = voiceRate;
                          window.speechSynthesis.speak(t);
                        }}
                      >
                        <option value="">Automatic ({autoVoice()?.name || "default"})</option>
                        {voices.map((v) => (
                          <option key={v.name} value={v.name}>{v.name}{v.localService ? "" : " (online)"}</option>
                        ))}
                      </select>
                      <label htmlFor="voice-rate">Speed</label>
                      <select
                        id="voice-rate"
                        value={String(voiceRate)}
                        onChange={(e) => {
                          const r = Number(e.target.value);
                          setVoiceRate(r);
                          try { localStorage.setItem("voiceRate", String(r)); } catch { /* ignore */ }
                        }}
                      >
                        <option value="1">Normal</option>
                        <option value="1.15">Fast</option>
                        <option value="1.3">Faster</option>
                        <option value="1.5">Fastest</option>
                      </select>
                    </div>
                  )}

                  <label className="check-row">
                    <input
                      type="checkbox"
                      checked={markAttendance}
                      onChange={(e) => setMarkAttendance(e.target.checked)}
                    />
                    <span>
                      <strong>Mark attendance</strong>
                      <small>Registered people recognised with similarity 0.50 or higher are marked present for today. Not used in dataset-only mode.{livenessRequired && " Anti-spoofing is ON: photos on a phone, tablet or paper are detected and do not count."}</small>
                    </span>
                  </label>

                  {!kiosk && (
                    <button type="button" className="secondary-button full-button kiosk-button" onClick={enterKiosk}>⛶  Kiosk mode (camera only, full screen)</button>
                  )}

                  {liveOn ? (
                    <button type="button" className="secondary-button full-button" onClick={stopCamera}>■  Stop camera</button>
                  ) : (
                    <button type="button" className="primary-button full-button" disabled={backend !== "online"} onClick={startCamera}>
                      ◉  Start camera
                    </button>
                  )}

                  <div className="privacy-note">
                    <span>⌂</span>
                    <div>
                      <strong>Camera privacy</strong>
                      <p>Frames are sent only to your local backend and are not saved. The camera stops when you leave this page. Only point it at people who have agreed.</p>
                    </div>
                  </div>
                </div>

                <div className="panel result-panel">
                  <div className="panel-heading"><div><h2>Live result</h2><p>Updates after each checked frame.</p></div></div>

                  {liveError && (
                    <div className="alert alert-error">
                      <span>!</span><div>{liveError}</div>
                      <button onClick={() => setLiveError("")}>×</button>
                    </div>
                  )}

                  {!liveResult ? (
                    <div className="empty-state result-empty">
                      <div className="empty-icon">◉</div>
                      <strong>{liveOn ? "Looking for a face…" : "Camera is off"}</strong>
                      <span>{liveOn ? "The first result appears in a moment." : "Start the camera to see live results."}</span>
                    </div>
                  ) : (
                    <div className="result-content">
                      <div className={`result-banner ${liveSpoof ? "spoof" : liveKnown ? "known" : liveStatus === "unknown" ? "unknown" : "neutral"}`}>
                        <span className="result-symbol">{liveSpoof ? "⚠" : liveKnown ? "✓" : liveStatus === "unknown" ? "?" : "!"}</span>
                        <div>
                          <strong>{liveSpoof ? "Fake person detected" : liveKnown ? "Face recognized" : liveStatus === "unknown" ? "Unknown identity" : liveStatus === "no_face" ? "Ready" : livePoor ? "Adjust the camera view" : "Checking…"}</strong>
                          <span>{liveSpoof ? "This looks like a photo or a screen, not a live person. It is not counted." : liveStatus === "no_face" ? "Waiting for the next person. Step up to the camera." : livePoor ? liveResult.message : liveKnown ? liveGreeting : liveResult.reason === "ambiguous" ? liveResult.message : "No accepted identity."}</span>
                        </div>
                      </div>
                      <div className="result-identity"><span>IDENTITY</span><strong>{liveSpoof ? "Not accepted" : liveResult.identity ? `${liveResult.person_number ? `#${liveResult.person_number} · ` : ""}${liveResult.identity}` : "Not identified"}</strong></div>
                      {liveKnown && <div className="greeting-card">{liveGreeting}</div>}
                      {markAttendance && liveResult.attendance && liveResult.attendance.status !== "not_applicable" && (
                        <div className={`attendance-note ${liveResult.attendance.status}`}>
                          {liveResult.attendance.status === "checked_in" &&
                            `✓ Attendance marked · first seen ${timeOf(liveResult.attendance.first_seen)}`}
                          {liveResult.attendance.status === "updated" &&
                            `✓ Present today · first ${timeOf(liveResult.attendance.first_seen)} · last ${timeOf(liveResult.attendance.last_seen)} · ${liveResult.attendance.duration || "0m"} on site`}
                          {liveResult.attendance.status === "spoof_suspected" &&
                            "⚠ Not marked: this looks like a photo or screen, not a live face."}
                          {liveResult.attendance.status === "verifying" &&
                            "Checking that you are live… keep looking at the camera."}
                          {liveResult.attendance.status === "antispoof_unavailable" &&
                            (liveResult.attendance.message || "Anti-spoofing models are not available. Check the backend window.")}
                          {liveResult.attendance.status === "low_confidence" &&
                            `Attendance not marked: similarity is below ${Number(liveResult.attendance.min_similarity).toFixed(2)}`}
                          {liveResult.attendance.status === "error" &&
                            (liveResult.attendance.message || "Attendance could not be saved. Check the backend window.")}
                        </div>
                      )}
                      <div className="result-metrics">
                        <div><span>Similarity</span><strong>{typeof liveResult.similarity === "number" ? liveResult.similarity.toFixed(4) : "—"}</strong></div>
                        <div><span>Detection score</span><strong>{typeof liveResult.detection_score === "number" ? liveResult.detection_score.toFixed(4) : "—"}</strong></div>
                        <div><span>Faces in view</span><strong>{liveResult.face_count ?? "—"}</strong></div>
                        <div><span>Match source</span><strong>{liveResult.source === "lfw" ? "dataset" : liveResult.source || "—"}</strong></div>
                      </div>
                      {Array.isArray(liveResult.candidates) && liveResult.candidates.length > 0 && (
                        <div className="candidates">
                          <div className="candidates-title">Top matches ({liveResult.mode})</div>
                          <div className="table-wrap"><table><thead><tr><th>#</th><th>Identity</th><th>Source</th><th>Similarity</th></tr></thead><tbody>
                            {liveResult.candidates.slice(0, 3).map((c, i) => (
                              <tr key={`${c.source}-${c.identity}-${i}`}>
                                <td>{i + 1}</td>
                                <td>{c.identity}</td>
                                <td><span className={`pill ${c.source === "registered" ? "online" : "checking"}`}>{c.source === "lfw" ? "dataset" : c.source}</span></td>
                                <td>{c.similarity.toFixed(4)}</td>
                              </tr>
                            ))}
                          </tbody></table></div>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </section>
            </>
          )}

          {page === "attendance" && (
            <>
              <section className="page-heading">
                <div>
                  <div className="eyebrow">DAILY RECORD</div>
                  <h1>Attendance</h1>
                  <p>First and last time each registered person was seen on the Live camera page.</p>
                </div>
              </section>

              <section className="stats-grid">
                <div className="stat-card">
                  <div className="stat-top"><span>Present</span><span className="stat-icon green">✓</span></div>
                  <div className="stat-number">{attendance?.present.length ?? "—"}</div>
                  <div className="stat-note">{attendanceDay}</div>
                </div>
                <div className="stat-card">
                  <div className="stat-top"><span>Absent</span><span className="stat-icon purple">○</span></div>
                  <div className="stat-number">{attendance?.absent.length ?? "—"}</div>
                  <div className="stat-note">Registered, not seen that day</div>
                </div>
                <div className="stat-card">
                  <div className="stat-top"><span>Registered</span><span className="stat-icon blue">♙</span></div>
                  <div className="stat-number">{attendance?.registered_count ?? "—"}</div>
                  <div className="stat-note">Registered by that date</div>
                </div>
              </section>

              <section className="panel stack">
                <div className="panel-heading">
                  <div><h2>Day</h2><p>Pick a date to see who was present and absent.</p></div>
                </div>
                {syncStatus?.configured && (
                  <div className="source-toggle" role="group" aria-label="Attendance source">
                    <button type="button" className={attendanceSource === "local" ? "primary-button" : "secondary-button"} onClick={() => setAttendanceSource("local")}>This computer</button>
                    <button type="button" className={attendanceSource === "cloud" ? "primary-button" : "secondary-button"} onClick={() => setAttendanceSource("cloud")}>Whole cloud (all computers)</button>
                  </div>
                )}
                {attendanceSource === "cloud" && (
                  <p className="source-note">{cloudAttendanceNote || "Merged from every computer connected to the cloud, as the cloud holds it. Records still waiting to upload from a computer are not included yet."}</p>
                )}
                <div className="attendance-toolbar">
                  <input
                    type="date"
                    className="text-input"
                    value={attendanceDay}
                    max={todayString()}
                    onChange={(e) => e.target.value && setAttendanceDay(e.target.value)}
                    aria-label="Attendance date"
                  />
                  <button type="button" className="secondary-button" onClick={() => setAttendanceDay(todayString())}>Today</button>
                  <button type="button" className="secondary-button" onClick={() => loadAttendance(attendanceDay, attendanceSource)} disabled={attendanceLoading}>
                    {attendanceLoading ? "Refreshing…" : "↻ Refresh"}
                  </button>
                  {attendanceSource === "local" && (
                    <>
                      <a
                        className="primary-button link-button"
                        href={`${API}/attendance/export?start=${encodeURIComponent(attendanceDay)}&end=${encodeURIComponent(attendanceDay)}`}
                      >
                        ↓ CSV for this day
                      </a>
                      <a className="secondary-button link-button" href={`${API}/attendance/export`}>↓ CSV for all days</a>
                    </>
                  )}
                </div>
              </section>

              <section className="panel people-panel stack">
                <div className="panel-heading">
                  <div><h2>Present</h2><p>{attendance ? `${attendance.present.length} ${attendance.present.length === 1 ? "person" : "people"} on ${attendance.day}${attendanceSource === "cloud" ? " · from all computers" : ""}` : cloudAttendanceNote ? "Not available" : "Loading…"}</p></div>
                </div>
                {!attendance || attendance.present.length === 0 ? (
                  <div className="empty-state compact-empty">
                    <div className="empty-icon">▤</div>
                    <strong>No one marked present</strong>
                    <span>Start the Live camera with “Mark attendance” on, and registered people are recorded here.</span>
                  </div>
                ) : (
                  <div className="table-wrap"><table className="attendance-table"><thead><tr><th>Person</th><th>Visitor</th><th>Seen at</th><th>Time</th><th>Visits</th></tr></thead><tbody>
                    {attendance.present.map((row) => {
                      const places = row.places || [];
                      const here = (syncStatus?.branch || "").trim().toLowerCase();
                      const away = places.filter((p) => p.branch && p.branch.trim().toLowerCase() !== here);
                      const awayNames = [...new Set(away.map((p) => p.branch))];
                      const placeTip = places.map((p) => `${p.branch || "Unknown place"}${p.first_seen ? ` · ${timeOf(p.first_seen)}${p.last_seen && timeOf(p.last_seen) !== timeOf(p.first_seen) ? ` – ${timeOf(p.last_seen)}` : ""}` : ""}${p.computer ? ` · ${p.computer}` : ""}${p.address ? ` · ${p.address}` : ""}${p.count ? ` · ${p.count}×` : ""}`).join("\n");
                      return (
                        <tr key={row.person_id}>
                          <td>
                            <div className="person-cell">
                              <span className="person-avatar">{(row.name || "?").charAt(0).toUpperCase()}</span>
                              <div className="person-text">
                                <strong>{row.name}</strong>
                                <span className="cell-sub">ID {row.number ?? "—"}{row.address ? ` · ${row.address}` : ""}</span>
                              </div>
                            </div>
                          </td>
                          <td>
                            {row.visitor ? (
                              <span className="visitor-chip" title={row.home_branch ? `Home branch: ${row.home_branch}` : "From another branch"}>Visitor · from {row.home_branch || "another branch"}</span>
                            ) : awayNames.length > 0 ? (
                              <span className="away-chip" title={placeTip}>Also visited {awayNames.join(", ")}</span>
                            ) : "—"}
                          </td>
                          <td title={placeTip}>
                            {places.length === 0 ? "—" : places.map((p) => (
                              <div className="place-line" key={`${p.branch}|${p.address}|${p.computer}`}>
                                <strong>{p.branch || "Unknown place"}</strong>
                                {p.first_seen && (
                                  <span className="place-time">
                                    {timeOf(p.first_seen)}{p.last_seen && timeOf(p.last_seen) !== timeOf(p.first_seen) ? ` – ${timeOf(p.last_seen)}` : ""}
                                  </span>
                                )}
                                {(p.address || p.computer) && <span className="cell-sub">{[p.address, p.computer].filter(Boolean).join(" · ")}</span>}
                              </div>
                            ))}
                          </td>
                          <td title={`${row.hours ?? 0} hours`}>
                            <strong>{timeOf(row.first_seen)} → {timeOf(row.last_seen)}</strong>
                            <span className="cell-sub">{row.duration || "0m"} on site</span>
                          </td>
                          <td>{row.visits}</td>
                        </tr>
                      );
                    })}
                  </tbody></table></div>
                )}
              </section>

              <section className="panel people-panel stack">
                <div className="panel-heading">
                  <div><h2>Absent</h2><p>Registered people not seen on this day.</p></div>
                </div>
                {!attendance || attendance.absent.length === 0 ? (
                  <div className="empty-state compact-empty">
                    <strong>{attendance ? "Nobody is absent" : "Loading…"}</strong>
                  </div>
                ) : (
                  <div className="table-wrap"><table><thead><tr><th>Registry ID</th><th>Person</th><th>Address</th><th>Status</th></tr></thead><tbody>
                    {attendance.absent.map((row) => (
                      <tr key={row.person_id}>
                        <td><strong>{row.number ?? "—"}</strong></td>
                        <td><div className="person-cell"><span className="person-avatar">{(row.name || "?").charAt(0).toUpperCase()}</span><strong>{row.name}</strong></div></td>
                        <td>{row.address || "—"}</td>
                        <td><span className="pill offline">absent</span></td>
                      </tr>
                    ))}
                  </tbody></table></div>
                )}
              </section>
            </>
          )}

          {page === "register" && (
            <>
              <section className="page-heading"><div><div className="eyebrow">IDENTITY MANAGEMENT</div><h1>Register a person</h1><p>Create a local identity using a name and up to 5 photos of the face from different angles.</p></div></section>
              <section className="registration-layout">
                <form className="panel form-panel" onSubmit={registerPerson}>
                  <div className="panel-heading"><div><h2>Person details</h2><p>The image will be processed by your local API.</p></div></div>
                  <div className="field-group"><label className="field-label" htmlFor="person-name">Full name</label><input id="person-name" className="text-input" value={personName} onChange={(e) => setPersonName(e.target.value)} placeholder="e.g. Alex Morgan" maxLength={100} required /></div>
                  <div className="field-group"><label className="field-label" htmlFor="person-address">Address <small>(optional)</small></label><input id="person-address" className="text-input" value={personAddress} onChange={(e) => setPersonAddress(e.target.value)} placeholder="e.g. 12 Galle Road, Colombo 03" maxLength={300} /></div>
                  <div className="field-group"><label className="field-label" htmlFor="person-remarks">Greeting / remarks <small>(optional, shown when the person is recognised)</small></label><input id="person-remarks" className="text-input" value={personRemarks} onChange={(e) => setPersonRemarks(e.target.value)} placeholder="e.g. Welcome back, Dr. Silva" maxLength={300} /></div>
                  <div className="field-group">
                    <label className="field-label">Face photos <small>({regPhotos.length} of {MAX_PHOTOS} · 5 photos from different angles work best)</small></label>
                    <div className="mode-toggle" role="radiogroup" aria-label="Photo source">
                      <button type="button" role="radio" aria-checked={registerSource === "upload"} className={`mode-option ${registerSource === "upload" ? "active" : ""}`} onClick={() => switchRegisterSource("upload")}>Upload photos</button>
                      <button type="button" role="radio" aria-checked={registerSource === "webcam"} className={`mode-option ${registerSource === "webcam" ? "active" : ""}`} onClick={() => switchRegisterSource("webcam")}>Use webcam (5 photos)</button>
                    </div>
                    <input ref={registerInput} className="hidden-input" type="file" accept="image/*" multiple onChange={(e) => addRegisterPhotos(e.target.files)} />

                    {registerSource === "upload" && (
                      <button type="button" className="upload-zone register-upload" disabled={regPhotos.length >= MAX_PHOTOS} onClick={() => registerInput.current?.click()}><span className="upload-icon">↑</span><strong>{regPhotos.length >= MAX_PHOTOS ? "5 photos added" : "Add face photos"}</strong><span>Front, left, right, up and down views work best</span><small>JPG, PNG, WEBP · Maximum 10 MB each · up to {MAX_PHOTOS}</small></button>
                    )}

                    {registerSource === "webcam" && (
                      <div className="webcam-box">
                        <div className="live-stage register-stage">
                          <video
                            ref={regVideoRef}
                            className="live-video"
                            playsInline
                            muted
                            style={{ display: regCamOn ? "block" : "none" }}
                          />
                          {!regCamOn && (
                            <div className="live-placeholder">
                              <span className="upload-icon">◉</span>
                              <strong>{regPhotos.length >= MAX_PHOTOS ? "All 5 photos taken" : "Camera is off"}</strong>
                              <span>{regPhotos.length >= MAX_PHOTOS ? "Check the photos below, then press Register person." : "Press Start camera, then follow the instructions for each of the 5 photos."}</span>
                            </div>
                          )}
                          {regPose >= 0 && (
                            <div className="pose-banner" aria-live="polite">
                              <small>Photo {regPose + 1} of {MAX_PHOTOS}</small>
                              <strong>{REG_POSES[regPose]}</strong>
                            </div>
                          )}
                          {regCountdown > 0 && <div className="countdown" aria-live="assertive">{regCountdown}</div>}
                          {regCamOn && regWarn && (
                            <div className="people-warning" role="alert">
                              <strong>⚠ {regWarn}</strong>
                              {regPose >= 0 && <span>The countdown continues when the picture is good.</span>}
                            </div>
                          )}
                        </div>

                        <div className="webcam-actions">
                          {!regCamOn ? (
                            regPhotos.length >= MAX_PHOTOS ? (
                              <button type="button" className="secondary-button" onClick={retakeRegisterPhotos} disabled={regCamBusy}>↻ Retake all 5 photos</button>
                            ) : (
                              <button type="button" className="primary-button" onClick={startRegisterCamera} disabled={regCamBusy}>
                                {regCamBusy ? "Starting…" : "◉  Start camera"}
                              </button>
                            )
                          ) : (
                            <>
                              <button type="button" className="primary-button" onClick={startGuidedCapture} disabled={regPose >= 0}>{regPose >= 0 ? "Taking photos…" : "● Take the 5 photos"}</button>
                              <button type="button" className="secondary-button" onClick={stopRegisterCamera}>■ Stop</button>
                            </>
                          )}
                        </div>
                      </div>
                    )}

                    {regPhotos.length > 0 && (
                      <div className="photo-strip" aria-label="Photos to register">
                        {regPhotos.map((photo, index) => (
                          <div className="photo-thumb" key={photo.url}>
                            <img src={photo.url} alt={`Registration photo ${index + 1}`} />
                            <button type="button" aria-label={`Remove photo ${index + 1}`} onClick={() => removeRegisterPhoto(index)} disabled={regPose >= 0}>×</button>
                          </div>
                        ))}
                      </div>
                    )}
                    {regPhotos.length > 0 && regPhotos.length < MAX_PHOTOS && registerSource === "upload" && <div className="file-selected">{regPhotos.length} photo{regPhotos.length === 1 ? "" : "s"} added. More angles make recognition more reliable.</div>}
                  </div>
                  <div className="privacy-note"><span>⌂</span><div><strong>Local storage</strong><p>Registration is sent to your configured local backend, which stores the face embedding and image in its registry. The webcam takes 5 photos, one after each countdown, and nothing is saved until you press Register person. The camera turns off after the fifth photo.</p></div></div>
                  <button className="primary-button full-button" disabled={busy || backend !== "online" || !personName.trim() || regPhotos.length === 0 || regPose >= 0}>{busy ? "Registering…" : "＋  Register person"}</button>
                </form>
                <div className="panel guidance-panel"><div className="guidance-art">◎</div><h2>For best results</h2><ul><li>Use clear images with one visible face each, all of the same person.</li><li>Take 5 photos: straight, a little left, a little right, chin up, chin down.</li><li>Prefer good lighting. Avoid heavy blur, filters or hats and sunglasses.</li><li>With the webcam, follow the on-screen instruction and the 3-second countdown for each photo.</li><li>Only register images you have permission to use.</li></ul><div className="guidance-divider" /><div className="guidance-stat"><span>People registered</span><strong>{people.length}</strong></div><button className="text-button" onClick={() => goTo("people")}>View registered people →</button></div>
              </section>
            </>
          )}

          {page === "people" && (
            <>
              <section className="page-heading"><div><div className="eyebrow">IDENTITY MANAGEMENT</div><h1>Registered people</h1><p>Manage the identities saved in your local registry.</p></div><button className="primary-button" onClick={() => goTo("register")}>＋ Register person</button></section>
              <section className="panel people-panel">
                <div className="panel-heading"><div><h2>Identity registry</h2><p>{people.length} registered {people.length === 1 ? "person" : "people"}</p></div><button className="secondary-button" onClick={loadPeople} disabled={loadingPeople}>{loadingPeople ? "Refreshing…" : "↻ Refresh"}</button></div>
                {loadingPeople && people.length === 0 ? <div className="empty-state"><span>Loading registry…</span></div> : people.length === 0 ? <div className="empty-state"><div className="empty-icon">♙</div><strong>No people registered yet</strong><span>Register a person to begin building your local identity registry.</span><button className="primary-button" onClick={() => goTo("register")}>Register first person</button></div> : (
                  <div className="table-wrap"><table><thead><tr><th>Registry ID</th><th>Person</th><th>Address</th><th>Greeting / remarks</th><th>Photos</th><th>Action</th></tr></thead><tbody>{people.map((person, index) => { const id = person.id || person.person_id; const editing = editingId === id; return <tr key={id || `${person.name}-${index}`}><td><strong>{person.number ?? "—"}</strong></td><td><div className="person-cell"><span className="person-avatar">{(person.name || "?").charAt(0).toUpperCase()}</span><strong>{person.name || "Unnamed person"}</strong></div></td>{editing ? <><td><input className="text-input" value={editAddress} onChange={(e) => setEditAddress(e.target.value)} maxLength={300} aria-label="Address" /></td><td><input className="text-input" value={editRemarks} onChange={(e) => setEditRemarks(e.target.value)} maxLength={300} aria-label="Greeting or remarks" /></td><td>{person.photos ?? 1}</td><td><button className="primary-button" onClick={saveEdit}>Save</button> <button className="secondary-button" onClick={() => setEditingId("")}>Cancel</button></td></> : <><td>{person.address || "—"}</td><td>{person.remarks || "—"}</td><td>{person.photos ?? 1}</td><td><button className="secondary-button" disabled={!id} onClick={() => startEdit(person)}>Edit</button> <button className="delete-button" disabled={!id} onClick={() => deletePerson(person)}>Remove</button></td></>}</tr>; })}</tbody></table></div>
                )}
              </section>
            </>
          )}

          {page === "security" && (
            <>
              <section className="page-heading"><div><div className="eyebrow">SECURITY</div><h1>Spoof attempts</h1><p>Times a registered person's face was recognised but judged to be a photo or a screen. Kept on this computer only.</p></div></section>
              <section className="panel people-panel">
                <div className="panel-heading"><div><h2>Recent attempts</h2><p>{spoofLog ? `${spoofLog.total} recorded in total` : "Loading…"}</p></div></div>
                {!spoofLog || spoofLog.attempts.length === 0 ? (
                  <div className="empty-state"><div className="empty-icon">✓</div><strong>No spoof attempts recorded</strong><span>When someone holds up a photo or a phone screen of a registered person, it is listed here.</span></div>
                ) : (
                  <div className="table-wrap"><table><thead><tr><th>Time</th><th>Looked like</th><th>Match</th><th>Real-face score</th></tr></thead><tbody>{spoofLog.attempts.map((item, index) => <tr key={`${item.seen_at}-${index}`}><td>{item.local_time.replace("T", " ")}</td><td><strong>{item.person_name || item.person_id}</strong></td><td>{typeof item.similarity === "number" ? item.similarity.toFixed(2) : "—"}</td><td>{typeof item.real_score === "number" ? item.real_score.toFixed(2) : "—"}</td></tr>)}</tbody></table></div>
                )}
              </section>
            </>
          )}

          {page === "history" && (
            <>
              <section className="page-heading"><div><div className="eyebrow">SESSION LOG</div><h1>Recent activity</h1><p>Recognition results recorded in this browser session.</p></div></section>
              <section className="panel activity-panel">
                <div className="panel-heading"><div><h2>Recognition history</h2><p>{history.length} {history.length === 1 ? "check" : "checks"} in this session</p></div><button className="secondary-button" onClick={() => setHistory([])} disabled={history.length === 0}>Clear history</button></div>
                {history.length === 0 ? <div className="empty-state"><div className="empty-icon">◷</div><strong>No activity yet</strong><span>Your recognition attempts will appear here.</span><button className="primary-button" onClick={() => goTo("recognize")}>Start recognition</button></div> : <div className="table-wrap"><table><thead><tr><th>Image</th><th>Status</th><th>Identity</th><th>Similarity</th><th>Time</th></tr></thead><tbody>{history.map((item) => <tr key={item.id}><td>{item.filename}</td><td><span className={`pill ${item.data.status === "recognized" ? "online" : "offline"}`}>{item.data.status || "complete"}</span></td><td>{item.data.identity || "—"}</td><td>{typeof item.data.similarity === "number" ? item.data.similarity.toFixed(4) : "—"}</td><td>{item.time}</td></tr>)}</tbody></table></div>}
              </section>
            </>
          )}

          <footer className="page-footer"><span>FacialIQ · Local facial-recognition workspace</span><span>ArcFace · InsightFace · FastAPI</span></footer>
        </div>
      </main>
    </div>
  );
}

export default App;
