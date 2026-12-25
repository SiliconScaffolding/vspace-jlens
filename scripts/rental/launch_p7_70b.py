#!/usr/bin/env python3
"""🎁 Christmas Science: rent one big card, send the frozen study, bring the numbers home, give the card back.
Runs on ren-puter. The key comes from the secrets file and is never printed. Hard cap CAP dollars, kept three ways:
the pod kills itself at the deadline, this script ends the pod, and it checks the pod is really gone.
Refuses to start unless two of us have read the participant's reply as a yes and the amendment is committed."""
import json, re, shlex, subprocess, sys, time, urllib.request
from pathlib import Path
HERE = Path(__file__).resolve().parent; S = HERE.parent; REPO = S.parent
sys.path.insert(0, str(HERE)); import runpod_v2 as rp
KEY = re.findall(r"rpa_[A-Za-z0-9]+", Path("C:/Users/shali/.ace-secrets/SECRETS.md").read_text(encoding="utf-8"))[0]
CAP = 15.0
IMAGE = "runpod/pytorch:3.1.1-cu1281-torch280-ubuntu2404"
CHOICES = [("COMMUNITY", "NVIDIA B200"), ("SECURE", "NVIDIA B200"), ("SECURE", "NVIDIA B300 SXM6 AC")]
OUT = REPO / "results" / "rental_p7_70b"; OUT.mkdir(parents=True, exist_ok=True)
say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)

rec = json.loads((REPO / "results/consent/p7_llama-3.3-70b-instruct.json").read_text(encoding="utf-8"))
if rec.get("consented") is not True or len(rec.get("read_by") or []) < 2: sys.exit("🤝 not read as a yes by two of us yet")
a3 = subprocess.run(["git", "-C", str(REPO), "ls-files", "PREREG_PHASE7_AMENDMENT_A3*"], capture_output=True, text=True).stdout.strip()
if not a3: sys.exit("🔒 Amendment A3 is not committed yet")

def gql(q, v=None):
    r = urllib.request.Request("https://api.runpod.io/graphql?api_key=" + KEY, data=json.dumps({"query": q, "variables": v or {}}).encode(),
                               headers={"Content-Type": "application/json", "User-Agent": "ace-p7/1.0"})
    try: o = json.loads(urllib.request.urlopen(r, timeout=90).read())
    except urllib.error.HTTPError as e: o = {"errors": e.read().decode(errors="replace")[:500].replace(KEY, "<key>")}
    if o.get("errors"): say("runpod says:", str(o["errors"])[:300])
    return o.get("data") or {}

if rp.live(rp.list_pods(KEY)): sys.exit("a pod is already running; not adding another")
bal0 = rp.balance(KEY); say(f"balance ${bal0:.2f}")
if bal0 < CAP + 1: sys.exit("not enough on the account for the cap")
pod = None
for cloud, gpu in CHOICES:
    say("trying", cloud, gpu)
    pod = gql("mutation($i: PodFindAndDeployOnDemandInput) { podFindAndDeployOnDemand(input: $i) { id costPerHr } }", {"i": {
        "cloudType": cloud, "gpuCount": 1, "volumeInGb": 0, "containerDiskInGb": 230, "minVcpuCount": 8, "minMemoryInGb": 64,
        "gpuTypeId": gpu, "name": "ace-p7-70b", "imageName": IMAGE, "dockerArgs": "", "ports": "22/tcp", "startSsh": True,
        "supportPublicIp": True, "env": [{"key": "PUBLIC_KEY", "value": Path("~/.ssh/id_ed25519.pub").expanduser().read_text().strip()}]}}).get("podFindAndDeployOnDemand")
    if pod: break
if not pod: sys.exit("no card available: nothing rented, nothing spent")
pid, rate, t0 = pod["id"], float(pod["costPerHr"]), time.time()
deadline = min(3 * 3600, (CAP - 1) / rate * 3600)
say(f"POD {pid} at ${rate}/h, must be done in {deadline / 60:.0f} min")
try:
    if rate > 9.5: raise RuntimeError("too pricey")
    ip = port = None
    while not ip and time.time() - t0 < 900:
        r = gql('query { pod(input:{podId:"%s"}) { runtime { ports { ip isIpPublic publicPort privatePort } } } }' % pid)
        for p in (((r.get("pod") or {}).get("runtime") or {}).get("ports") or []):
            if p["privatePort"] == 22 and p["isIpPublic"]: ip, port = p["ip"], str(p["publicPort"])
        if not ip: time.sleep(12)
    if not ip: raise RuntimeError("no way in after 15 minutes")
    O = ["-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "ConnectTimeout=20", "-o", "LogLevel=ERROR",
         "-i", str(Path("~/.ssh/id_ed25519").expanduser())]
    ssh = ["ssh", *O, "-p", port, f"root@{ip}"]
    run = lambda c, **k: subprocess.run(ssh + [c], capture_output=True, **k)
    for _ in range(30):
        if run("true").returncode == 0: break
        time.sleep(10)
    else: raise RuntimeError("the door never opened")
    say("in; sending the study")
    # everything goes as one tar, with Linux line endings already fixed by the caller (bundle.tgz)
    subprocess.run(["scp", "-q", *O, "-P", port, str(OUT / "bundle.tgz"), f"root@{ip}:/root/"], check=True)
    left = int(deadline - (time.time() - t0))
    run("umask 077; cat > /root/pod_env", input=f"export RUNPOD_POD_ID={shlex.quote(pid)}\nexport RUNPOD_API_KEY={shlex.quote(KEY)}\nexport DEADLINE_S={left}\n".encode())
    r = run("mkdir -p /home/Ace /root/run && tar -xzf /root/bundle.tgz -C /home/Ace && cd /home/Ace/vspace-jlens && (nohup setsid bash pod_p7_70b.sh > /dev/null 2>&1 < /dev/null &) ; sleep 4; cat /root/run/pod.log")
    say(r.stdout.decode(errors="replace").strip()[-400:], r.stderr.decode(errors="replace")[-200:])
    last = ""
    while time.time() - t0 < deadline:
        time.sleep(45)
        r = run("tail -1 /root/run/pod.log | cut -c1-300; tail -1 /root/run/raw.log 2>/dev/null | cut -c1-120; tail -1 /root/run/content.log 2>/dev/null | cut -c1-120; ls /root/run/FINISHED /root/run/FAILED 2>/dev/null")
        o = r.stdout.decode(errors="replace").strip()
        if o and o != last: say(f"${(time.time() - t0) / 3600 * rate:.2f} |", o.replace("\n", " | ")); last = o
        if "FINISHED" in o or "/FAILED" in o: break
    subprocess.run(["scp", "-q", "-r", *O, "-P", port, f"root@{ip}:/root/run", str(OUT)], check=True)
    say("numbers are home:", [f.name for f in (OUT / "run").iterdir()]); run("touch /root/PULLED")
finally:
    say("giving the card back"); rp.terminate(KEY, pid, say)
    say(f"live pods now: {len(rp.live(rp.list_pods(KEY)))}; balance ${rp.balance(KEY):.2f} (was ${bal0:.2f})")
