"""Manim scene explaining one mathematically consistent CNN training step."""

from __future__ import annotations

import numpy as np
from manim import (
    BLUE_D,
    BLUE_E,
    Create,
    DOWN,
    FadeIn,
    FadeOut,
    LEFT,
    Line,
    MathTex,
    ManimColor,
    MovingCameraScene,
    ORIGIN,
    Rectangle,
    ReplacementTransform,
    RIGHT,
    Square,
    Text,
    Transform,
    UP,
    VGroup,
    ValueTracker,
    always_redraw,
    config,
    interpolate_color,
    linear,
)


BG = "#111820"
PAPER = "#F3E9D2"
BROWN = "#B46A3C"
GOLD = "#D6A83A"
RUST = "#8F4935"
BLUE = "#36A9C5"
MUTED = "#8797A1"
GREEN = "#6BAA75"

config.background_color = BG


def label(text: str, size: int = 28, color: str = PAPER) -> Text:
    return Text(text, font="DejaVu Sans", font_size=size, color=color)


def pixel_grid(values: np.ndarray, color: str, cell: float = 0.17) -> VGroup:
    grid = VGroup()
    lo, hi = float(values.min()), float(values.max())
    scaled = (values - lo) / max(hi - lo, 1e-9)
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            square = Square(cell, stroke_width=0.5, stroke_color=MUTED)
            square.set_fill(
                interpolate_color(ManimColor(BG), ManimColor(color), float(scaled[row, col])),
                1,
            )
            square.move_to((col * cell, -row * cell, 0))
            grid.add(square)
    grid.center()
    return grid


def bar_chart(values: np.ndarray, colors: list[str], width: float = 5.4) -> VGroup:
    chart = VGroup()
    max_abs = max(float(np.max(np.abs(values))), 1e-9)
    baseline = Line(LEFT * width / 2, RIGHT * width / 2, color=MUTED, stroke_width=1)
    chart.add(baseline)
    for index, value in enumerate(values):
        height = max(0.035, 1.65 * abs(float(value)) / max_abs)
        bar = Rectangle(width=0.36, height=height, stroke_width=0, fill_opacity=1, fill_color=colors[index])
        direction = 1 if value >= 0 else -1
        bar.move_to(LEFT * (width / 2 - 0.38 - index * 0.52) + UP * direction * height / 2)
        class_id = label(str(index), 16, MUTED).next_to(bar, DOWN if direction > 0 else UP, buff=0.08)
        chart.add(bar, class_id)
    return chart


class DeepLearningTrainingLoop(MovingCameraScene):
    """Animate the forward pass, exact loss gradient, and one SGD update."""

    def construct(self) -> None:
        rng = np.random.default_rng(7)
        logits = np.array([-0.8, 0.4, 1.1, -0.2, 0.7, -1.0, 2.0, 0.1, 0.9, -0.5])
        target = 6
        shifted = logits - logits.max()
        probabilities = np.exp(shifted) / np.exp(shifted).sum()
        loss = -np.log(probabilities[target])
        logit_gradient = probabilities.copy()
        logit_gradient[target] -= 1.0
        learning_rate = 0.1
        theta_before = 0.72
        representative_gradient = 0.84
        theta_after = theta_before - learning_rate * representative_gradient

        title = label("ANATOMY OF ONE CNN TRAINING STEP", 34).to_edge(UP, buff=0.25)
        subtitle = label("forward computation  ->  scalar error  ->  backward correction", 18, MUTED)
        subtitle.next_to(title, DOWN, buff=0.1)
        stages = ["image", "features", "logits", "softmax", "loss", "SGD"]
        tracker = VGroup()
        for i, name in enumerate(stages):
            number = label(f"0{i + 1}", 15, BROWN)
            name_label = label(name, 14, MUTED).next_to(number, DOWN, buff=0.04)
            node = VGroup(number, name_label).arrange(DOWN, buff=0.02)
            tracker.add(node)
        tracker.arrange(RIGHT, buff=0.55).next_to(subtitle, DOWN, buff=0.2)
        connectors = VGroup(*[
            Line(tracker[i].get_right(), tracker[i + 1].get_left(), color="#384650", stroke_width=2)
            for i in range(5)
        ])
        self.play(FadeIn(title), FadeIn(subtitle), FadeIn(connectors), FadeIn(tracker), run_time=1.5)

        def activate(index: int) -> None:
            self.play(
                tracker[index][0].animate.set_color(BLUE),
                tracker[index][1].animate.set_color(PAPER),
                run_time=0.35,
            )

        activate(0)
        channels = VGroup()
        for i, color in enumerate([RUST, GREEN, BLUE_D]):
            values = rng.random((8, 8))
            channel = pixel_grid(values, color).shift(RIGHT * (i - 1) * 0.26 + UP * (i - 1) * 0.2)
            channels.add(channel)
        channels.move_to(LEFT * 3.6 + DOWN * 0.55)
        tensor_math = MathTex(r"x\in\mathbb{R}^{3\times32\times32}", color=PAPER).scale(0.72)
        tensor_math.next_to(channels, DOWN, buff=0.35)
        tensor_note = label("3 color channels; 3,072 measured numbers", 18, MUTED).next_to(tensor_math, DOWN, buff=0.14)
        self.play(FadeIn(channels, shift=UP * 0.25), FadeIn(tensor_math), FadeIn(tensor_note), run_time=1.2)
        self.wait(0.7)

        activate(1)
        kernel = Square(0.53, color=GOLD, stroke_width=4).move_to(channels.get_center() + UP * 0.25 + LEFT * 0.3)
        conv_math = MathTex(r"a_{kij}=\sigma\!\left(\sum_{c,u,v}K_{kcuv}x_{c,i+u,j+v}+b_k\right)", color=PAPER)
        conv_math.scale(0.6).move_to(RIGHT * 2.25 + DOWN * 2.35)
        feature_maps = VGroup(*[
            pixel_grid(
                rng.random((6, 6)),
                interpolate_color(ManimColor(BROWN), ManimColor(BLUE), i / 3),
                0.16,
            ).shift(RIGHT * i * 0.2 + UP * i * 0.14)
            for i in range(4)
        ]).move_to(RIGHT * 2.7 + DOWN * 0.55)
        arrow = Line(channels.get_right() + RIGHT * 0.3, feature_maps.get_left() + LEFT * 0.3, color=GOLD, stroke_width=4)
        self.play(FadeIn(kernel), Create(arrow), run_time=0.7)
        self.play(kernel.animate.shift(RIGHT * 0.55), run_time=0.8, rate_func=linear)
        self.play(kernel.animate.shift(DOWN * 0.55 + LEFT * 0.25), FadeIn(feature_maps), FadeIn(conv_math), run_time=1.0)
        self.wait(0.8)

        activate(2)
        feature_vector = MathTex(r"h=f_\theta(x)\in\mathbb{R}^{128}", color=PAPER).scale(0.65)
        feature_vector.move_to(LEFT * 3.3 + DOWN * 2.25)
        logits_math = MathTex(r"z=Wh+b\in\mathbb{R}^{10}", color=PAPER).scale(0.72).move_to(RIGHT * 2.2 + DOWN * 2.35)
        logits_chart = bar_chart(logits, [BLUE if i == target else BROWN for i in range(10)]).move_to(DOWN * 0.55)
        self.play(
            FadeOut(channels), FadeOut(kernel), FadeOut(arrow), FadeOut(tensor_math), FadeOut(tensor_note),
            feature_maps.animate.move_to(LEFT * 4.4 + DOWN * 0.55).scale(0.85),
            FadeOut(conv_math), FadeIn(feature_vector), FadeIn(logits_chart), FadeIn(logits_math), run_time=1.1,
        )
        self.wait(0.8)

        activate(3)
        prob_chart = bar_chart(probabilities, [BLUE if i == target else GOLD for i in range(10)]).move_to(DOWN * 0.55)
        softmax_math = MathTex(r"p_k=\frac{e^{z_k}}{\sum_j e^{z_j}}", color=PAPER).scale(0.8).move_to(RIGHT * 2.3 + DOWN * 2.3)
        probability_note = label(f"class 6 probability = {probabilities[target]:.3f}", 20, BLUE).move_to(LEFT * 2.3 + DOWN * 2.3)
        self.play(
            FadeOut(feature_maps), FadeOut(feature_vector), FadeOut(logits_math),
            ReplacementTransform(logits_chart, prob_chart), FadeIn(softmax_math), FadeIn(probability_note), run_time=1.2,
        )
        self.wait(1.0)

        activate(4)
        loss_math = MathTex(r"L=-\log p_y", rf"=-\log({probabilities[target]:.3f})={loss:.3f}", color=PAPER)
        loss_math.scale(0.8).move_to(UP * 0.15)
        gradient_math = MathTex(r"\frac{\partial L}{\partial z}=p-y_{\mathrm{one\!\!-\!hot}}", color=BLUE).scale(0.72)
        gradient_math.next_to(loss_math, DOWN, buff=0.45)
        gradient_note = label(
            f"target-class derivative: {probabilities[target]:.3f} - 1 = {logit_gradient[target]:.3f}", 19, MUTED
        ).next_to(gradient_math, DOWN, buff=0.28)
        self.play(FadeOut(prob_chart), FadeOut(softmax_math), FadeOut(probability_note), FadeIn(loss_math), run_time=0.8)
        self.play(FadeIn(gradient_math), FadeIn(gradient_note), run_time=0.8)
        self.wait(1.2)

        activate(5)
        self.play(FadeOut(loss_math), FadeOut(gradient_math), FadeOut(gradient_note), run_time=0.5)
        update_math = MathTex(r"\theta_{t+1}=\theta_t-\eta\nabla_\theta L", color=PAPER).scale(0.95).move_to(UP * 0.2)
        update_numbers = MathTex(
            rf"{theta_before:.3f}-({learning_rate:.1f})({representative_gradient:.2f})={theta_after:.3f}", color=BLUE
        ).scale(0.82).next_to(update_math, DOWN, buff=0.35)
        axis = Line(LEFT * 3, RIGHT * 3, color=MUTED).move_to(DOWN * 1.45)
        theta = ValueTracker(theta_before)
        dot = always_redraw(
            lambda: Square(0.18, fill_color=BLUE, fill_opacity=1, stroke_width=0).move_to(
                axis.point_from_proportion(theta.get_value())
            )
        )
        before = label("parameter before", 17, BROWN).next_to(axis, DOWN, buff=0.2).shift(RIGHT * 1.3)
        correction = label("gradient pushes against increasing loss", 18, MUTED).next_to(before, DOWN, buff=0.12)
        self.play(FadeIn(update_math), FadeIn(axis), FadeIn(dot), FadeIn(before), run_time=0.8)
        self.play(theta.animate.set_value(theta_after), FadeIn(update_numbers), FadeIn(correction), run_time=1.5)
        loop_note = label("The next minibatch repeats the same six operations.", 23, GOLD).to_edge(DOWN, buff=0.3)
        self.play(FadeIn(loop_note), run_time=0.7)
        self.wait(2)
