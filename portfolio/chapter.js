// © 2026 Akhil Mavallapalli. All rights reserved: personal content, not covered by the AGPL. See NOTICE.md.
/** This chapter's text and settings. The fields are explained in templates/chapter/chapter.js. */
export default {
  order: 70,
  pill: "Learning dynamics",
  title: "How regularizers shape learning",
  body: "One fixed network on CIFAR-10, four training recipes, five matched seeds each. The question was how each recipe changes what the network learns, forgets, and feels sure about.",
  lesson: "Write the hypothesis down first. Then let it be wrong.",
  hire: "Two hypotheses went in. Neither held up, and the write-up says so.",
  skills: ["PyTorch", "Calibration", "Paired seeds", "Experiment design"],
  links: [
    { href: "./", label: "Case study + results table" },
    { href: "https://github.com/ak-kalashnikov/how-regularizers-shape-learning", label: "Code" },
  ],
  pages: [
    { title: "The surprise", body: "Label smoothing was expected to improve calibration. Validation calibration error rose instead, from 0.043 to 0.071." },
    { title: "The best recipe here", body: "Weight decay had the best test accuracy of the four at 90.7%, against 89.3% for the baseline. It also forgot more training examples along the way." },
    { title: "How far to trust it", body: "Exploratory: five seeds, one architecture, 30 epochs. A confirmatory run would need at least ten paired seeds." },
  ],
  form: "seeker",
  color: 0xc084fc,
  accent: 0xff7a59,
  island: { radius: 19, front: 10.5 },
  classic: { order: 70, date: "July 2026", featured: true },
  topic: "learning dynamics",
};
