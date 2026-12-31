set -euo pipefail
echo "🖥️ Booting a clean Debian 13 guest"
sudo apt-get update -qq
sudo apt-get install -y --no-install-recommends qemu-system-x86 qemu-utils cloud-image-utils seabios
image=debian-13-genericcloud-amd64.qcow2
curl -fsSL --retry 3 "https://cloud.debian.org/images/cloud/trixie/latest/$image" -o "$image"
echo "4ed4ca0324d7467c10414767eb175df9f72e8e848c3d5fcc708de1809980fadbda640d108b25124ec2b575391229f24392d95e6ee3c7f4039f7c42dbf70ab4cd  $image" | sha512sum -c -
qemu-img resize "$image" 24G
ssh-keygen -q -t ed25519 -N '' -f guest-key
printf '#cloud-config\nssh_authorized_keys:\n  - %s\n' "$(cat guest-key.pub)" > user-data
cloud-localds seed.img user-data
sudo runuser -u "$USER" -g kvm -- qemu-system-x86_64 -enable-kvm -cpu host -smp 3 -m 6G -display none -serial file:console.log \
  -drive file="$image",if=virtio,format=qcow2 -drive file=seed.img,format=raw,if=virtio \
  -nic user,model=virtio-net-pci,hostfwd=tcp:127.0.0.1:2255-:22 -daemonize
opts=(-i guest-key -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=5)
guest() { ssh "${opts[@]}" -p 2255 debian@127.0.0.1 "$@"; }
for _ in {1..45}; do
  if guest true; then break; fi
  sleep 3
done
guest 'cloud-init status --wait; cat /etc/os-release; id' || { tail -40 console.log; exit 1; }
scp "${opts[@]}" -P 2255 Jarvis-Linux-x64.tar.gz probes.tar.gz validation/{run,launch}.py debian@127.0.0.1:
guest 'bash -se' <<'GUEST'
sudo apt-get update -qq
sudo apt-get install -y --no-install-recommends python3 xauth xvfb xdotool libegl1 libgl1 libxcb-cursor0 libxkbcommon-x11-0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-randr0 libxcb-render-util0 libxcb-shape0 libportaudio2 libnss3 libasound2t64 libatk-bridge2.0-0t64 libcups2t64 libgbm1 libgtk-3-0t64 fonts-liberation libdbus-1-3 libxcomposite1 libxdamage1 libxfixes3 libxrandr2 libxss1
mkdir installed probes
tar xzf Jarvis-Linux-x64.tar.gz -C installed
tar xzf probes.tar.gz -C probes
echo "🧪 Validating the downloaded Chromium without an installed fallback"
test ! -e /opt/google/chrome/chrome
xvfb-run -a python3 -u run.py --browser-only
GUEST
