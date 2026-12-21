/** Shows saved ResNet-50 outputs: one photo, one layer, up to eight channels. */
const $ = (id) => document.getElementById(id);
const DATA = "data/resnet50/";
const WHAT = {
  InputTensor: "The photo, with each colour shifted and scaled the way the network expects.",
  Conv2d: "A convolution: every output number is a weighted sum over a small patch of the layer before.",
  BatchNorm2d: "Batch normalization: each channel is shifted and scaled with numbers stored during training.",
  ReLU: "ReLU: negative numbers become zero.",
  MaxPool2d: "Max pooling: keeps the largest number in each small patch, which halves the width and height.",
  Bottleneck: "The end of a residual block: the result of its convolutions plus the block's own input, then ReLU.",
  AdaptiveAvgPool2d: "Average pooling: each channel becomes one number, its average over the picture.",
  Linear: "The classifier: 1,000 scores, one per class.",
};
const manifest = await (await fetch(`${DATA}manifest.json`)).json();
let image;
let bytes;

function draw() {
  const t = image.tensors[$("layer").value];
  $("slide").value = $("layer").value;
  $("prev").disabled = t === image.tensors[0];
  $("next").disabled = t === image.tensors.at(-1);
  const [c, h = 1, w = 1] = t.shape;
  const flat = t.shape.length === 1 || h * w === 1;
  $("about").textContent = `${WHAT[t.module] ?? t.module} Output: ${flat ? `${c.toLocaleString("en-US")} numbers` : `${c.toLocaleString("en-US")} channels of ${h} × ${w}`}, from ${t.min.toFixed(2)} to ${t.max.toFixed(2)}.`;
  const values = new Uint8Array(bytes, t.offset, t.length);
  const shown = t.channels ?? [...Array(c).keys()];
  const maps = flat ? [["all numbers, in rows", values.length > 40 ? Math.ceil(Math.sqrt(values.length)) : values.length, 0]] : shown.map((id, i) => [`channel ${id}`, w, i * w * h]);
  $("maps").replaceChildren(
    ...maps.map(([label, wide, start]) => {
      const high = flat ? Math.ceil(values.length / wide) : h;
      const canvas = Object.assign(document.createElement("canvas"), { width: wide, height: high });
      const ctx = canvas.getContext("2d");
      const pixels = ctx.createImageData(wide, high);
      for (let i = 0; i < wide * high; i++) {
        const v = values[start + i] ?? 0;
        pixels.data.set([v, v, v, start + i < values.length ? 255 : 0], i * 4);
      }
      ctx.putImageData(pixels, 0, 0);
      const box = document.createElement("div");
      box.append(canvas, label);
      return box;
    })
  );
}

async function pick(index) {
  image = manifest.images[index];
  bytes = await (await fetch(DATA + image.binary.split("/").pop())).arrayBuffer();
  $("crop").src = `images/resnet50/${image.crop_file.split("/").pop()}`;
  $("crop").alt = image.object;
  $("credit").innerHTML = `${image.object}. ${image.license}, <a href="${image.source}">source</a>`;
  $("top5").innerHTML = image.top5.map((t) => `<tr><td>${t.label}</td><td class="num">${(t.probability * 100).toFixed(1)}%</td></tr>`).join("");
  draw();
}

$("photo").innerHTML = manifest.images.map((x, i) => `<option value="${i}">${x.object}</option>`).join("");
$("layer").innerHTML = manifest.images[0].tensors.map((t, i) => `<option value="${i}">${i + 1}. ${t.name}</option>`).join("");
$("slide").max = manifest.images[0].tensors.length - 1;
const go = (to) => (($("layer").value = to), draw());
$("photo").addEventListener("change", () => pick($("photo").value));
$("layer").addEventListener("change", draw);
$("slide").addEventListener("input", () => go($("slide").value));
$("prev").addEventListener("click", () => go(+$("layer").value - 1));
$("next").addEventListener("click", () => go(+$("layer").value + 1));
pick(0);
