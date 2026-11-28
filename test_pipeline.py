"""
Testes Automatizados de Unidade e Integração (test_pipeline.py)
Valida a lógica matemática e espacial dos módulos:
1. CattleCounter (Persistência de IDs, contagem ativa e LineZone)
2. CattleTracker (Associação de Bboxes com ByteTrack)
3. HUD Drawing (Renderização gráfica e sobreposição de telemetria)
4. Cache de detecções isolado por modelo
"""

import unittest
from pathlib import Path
import numpy as np
import supervision as sv

from src import config
from src.counter import CattleCounter
from src.tracker import CattleTracker
from main import draw_hud
from validate import (
    cache_path,
    decoded_window_limit,
    frame_is_pasture,
    trailing_pasture_cut,
)


class TestValidationCache(unittest.TestCase):
    def test_model_variants_use_separate_detection_caches(self):
        base = cache_path(
            Path("gado.webm"), 0, 644, 0.15, 0.60, 640, config.MODEL_WEIGHTS
        )
        fine_tuned = cache_path(
            Path("gado.webm"), 0, 644, 0.15, 0.60, 640, "models/best_a.pt"
        )

        self.assertEqual(base.name, "gado_f0_644_c0.15_i0.60_s640.npz")
        self.assertEqual(
            fine_tuned.name, "gado_f0_644_c0.15_i0.60_s640_mbest_a.npz"
        )


class TestDecodedFrameCount(unittest.TestCase):
    def test_cache_name_uses_decoded_frame_count(self):
        """T11: gado.webm declara 645 mas decodifica 644 — o cache usa 644."""
        name = cache_path(
            Path("gado.webm"), 0, decoded_window_limit(645, 644),
            0.15, 0.60, 640, config.MODEL_WEIGHTS,
        ).name
        self.assertEqual(name, "gado_f0_644_c0.15_i0.60_s640.npz")
        # Janela cheia (sem EOF): mantém o pedido.
        self.assertEqual(decoded_window_limit(150, 150), 150)


class TestVignetteCut(unittest.TestCase):
    def test_vignette_detection_on_synthetic_frames(self):
        """T15: cartela clara e fundido a preto não são pasto; verde é pasto."""
        pasture = np.full((64, 64, 3), (60, 140, 60), dtype=np.uint8)  # BGR verde
        white = np.full((64, 64, 3), 255, dtype=np.uint8)  # cartela clara
        black = np.zeros((64, 64, 3), dtype=np.uint8)  # fundido a preto
        self.assertTrue(frame_is_pasture(pasture))
        self.assertFalse(frame_is_pasture(white))
        self.assertFalse(frame_is_pasture(black))

        # Cauda sem pasto (amostras 60 e 90 ruins) → corta em 60 - 30 = 30.
        sampled = [(0, True), (30, True), (60, False), (90, False)]
        self.assertEqual(trailing_pasture_cut(sampled, 30, 2), 30)
        # Termina em pasto → sem corte; trecho de 1 amostra → sem corte.
        self.assertIsNone(trailing_pasture_cut([(0, True), (30, True)], 30, 2))
        self.assertIsNone(trailing_pasture_cut([(0, True), (30, False)], 30, 2))


class TestEndFrameCut(unittest.TestCase):
    @staticmethod
    def effective_total(total_frames: int, end_frame) -> int:
        # Mesma regra de main.py: corta só se 0 < end_frame < total_frames.
        if end_frame is not None and 0 < end_frame < total_frames:
            return end_frame
        return total_frames

    def test_end_frame_limits_processing(self):
        self.assertEqual(self.effective_total(644, 491), 491)
        self.assertEqual(self.effective_total(644, None), 644)
        self.assertEqual(self.effective_total(644, 644), 644)
        self.assertEqual(self.effective_total(644, 999), 644)
        self.assertEqual(self.effective_total(644, 0), 644)

    def test_end_frame_default_matches_config(self):
        self.assertIsNone(config.END_FRAME)


class TestLongPersistenceBoundary(unittest.TestCase):
    def test_fifteen_frame_boundary_with_real_threshold(self):
        """Borda com o limiar real (15): 14 não confirma, 15 confirma."""
        counter = CattleCounter(
            frame_width=1280,
            frame_height=720,
            min_persistence=15,
        )
        dets = sv.Detections(
            xyxy=np.array([[100, 100, 150, 150]], dtype=np.float32),
            confidence=np.array([0.85]),
            tracker_id=np.array([10]),
        )
        for _ in range(14):
            counts = counter.update(dets)
            self.assertEqual(counts["confirmed_unique_total"], 0)
        counts = counter.update(dets)
        self.assertEqual(counts["confirmed_unique_total"], 1)


class TestTuneEvaluateRegression(unittest.TestCase):
    def test_evaluate_confirms_stable_tracks(self):
        """Regressão de tune.evaluate() com detecções sintéticas fixas."""
        from tune import evaluate

        detections = []
        for i in range(20):
            # Dois animais com deslocamento pequeno e constante (track estável).
            detections.append(
                sv.Detections(
                    xyxy=np.array([
                        [100 + i, 100, 150 + i, 150],
                        [300, 300 + i, 350, 350 + i],
                    ], dtype=np.float32),
                    confidence=np.array([0.9, 0.88]),
                    class_id=np.array([0, 0]),
                )
            )
        result = evaluate(
            detections,
            fps=30,
            width=1280,
            height=720,
            activation=0.30,
            matching=0.90,
            lost_buffer=45,
            min_persistence=15,
            tolerance=0,
        )
        self.assertEqual(result["confirmed"], 2)
        self.assertEqual(result["total_ids"], 2)
        self.assertAlmostEqual(result["frag"], 1.0)


class TestReportQuartiles(unittest.TestCase):
    def test_quartiles_split_new_confirmed(self):
        from report import build_quartiles
        history = [{"frame": i + 1, "active": 2, "confirmed": i + 1} for i in range(8)]
        quartis = build_quartiles(history, n=4)
        self.assertEqual(len(quartis), 4)
        self.assertEqual([q["novos_confirmados"] for q in quartis], [2, 2, 2, 2])
        self.assertEqual(quartis[0]["frame_ini"], 1)
        self.assertEqual(quartis[-1]["frame_fim"], 8)

    def test_quartiles_empty_history(self):
        from report import build_quartiles
        self.assertEqual(build_quartiles([], n=4), [])


class TestJumpGuard(unittest.TestCase):
    def _tracked(self, box, tid):
        return sv.Detections(
            xyxy=np.array([box], dtype=np.float32),
            confidence=np.array([0.9]),
            class_id=np.array([0]),
            tracker_id=np.array([tid]),
        )

    def test_teleport_splits_id(self):
        """Salto entre frames consecutivos ganha ID negativo novo."""
        from src.tracker import CattleTracker

        trk = CattleTracker(jump_max_shift=1.0)
        trk._frame_index = 1
        d1 = self._tracked((100, 100, 150, 150), 5)
        trk._split_jumps(d1)
        self.assertEqual(int(d1.tracker_id[0]), 5)
        trk._frame_index = 2
        d2 = self._tracked((400, 400, 450, 450), 5)
        trk._split_jumps(d2)
        self.assertEqual(int(d2.tracker_id[0]), -1)

    def test_stable_track_keeps_id(self):
        """Deslocamento pequeno mantém o ID original."""
        from src.tracker import CattleTracker

        trk = CattleTracker(jump_max_shift=1.0)
        trk._frame_index = 1
        trk._split_jumps(self._tracked((100, 100, 150, 150), 5))
        trk._frame_index = 2
        d2 = self._tracked((105, 100, 155, 150), 5)
        trk._split_jumps(d2)
        self.assertEqual(int(d2.tracker_id[0]), 5)
        self.assertEqual(trk._remap, {})

    def test_gap_reappearance_not_split(self):
        """Reaparecimento após ausência não divide (reativação do ByteTrack)."""
        from src.tracker import CattleTracker

        trk = CattleTracker(jump_max_shift=1.0)
        trk._frame_index = 1
        trk._split_jumps(self._tracked((100, 100, 150, 150), 5))
        trk._frame_index = 4
        d2 = self._tracked((400, 400, 450, 450), 5)
        trk._split_jumps(d2)
        self.assertEqual(int(d2.tracker_id[0]), 5)

    def test_disabled_guard_is_passthrough(self):
        """Com jump_max_shift=0.0 o update não remapeia nada."""
        from src.tracker import CattleTracker

        trk = CattleTracker(jump_max_shift=0.0)
        ids = set()
        for x in (100, 200, 300):
            out = trk.update(
                sv.Detections(
                    xyxy=np.array([[x, 100, x + 50, 150]], dtype=np.float32),
                    confidence=np.array([0.9]),
                    class_id=np.array([0]),
                )
            )
            if out.tracker_id is not None and len(out.tracker_id):
                ids.add(int(out.tracker_id[0]))
        self.assertEqual(len(ids), 1)
        self.assertEqual(trk._remap, {})


class TestCattleSystem(unittest.TestCase):

    def setUp(self):
        self.width = 1280
        self.height = 720
        self.counter = CattleCounter(
            frame_width=self.width,
            frame_height=self.height,
            min_persistence=5,  # 5 frames para teste rápido
            enable_linezone=True,
            line_start_rel=(0.1, 0.5),
            line_end_rel=(0.9, 0.5),
        )

    def test_empty_detections(self):
        """Verifica se detecções vazias não quebram o contador."""
        empty_dets = sv.Detections.empty()
        counts = self.counter.update(empty_dets)
        self.assertEqual(counts["active_in_frame"], 0)
        self.assertEqual(counts["confirmed_unique_total"], 0)

    def test_persistence_filter(self):
        """
        Verifica se um boi só é contado no 'total_confirmado'
        após persistir pela quantidade mínima de frames configurada.
        """
        # Simula boi com ID #10
        xyxy = np.array([[100, 100, 150, 150]], dtype=np.float32)
        dets = sv.Detections(
            xyxy=xyxy,
            confidence=np.array([0.85]),
            class_id=np.array([19]),
            tracker_id=np.array([10]),
        )

        # Envia por 4 frames (ainda não atingiu 5 frames)
        for _ in range(4):
            counts = self.counter.update(dets)
            self.assertEqual(counts["active_in_frame"], 1)
            self.assertEqual(counts["confirmed_unique_total"], 0)

        # No 5º frame, deve ser confirmado no totalizador
        counts = self.counter.update(dets)
        self.assertEqual(counts["active_in_frame"], 1)
        self.assertEqual(counts["confirmed_unique_total"], 1)

    def test_spurious_noise_filtered(self):
        """
        Falsos positivos (ex: pedra/folha detectada por apenas 2 frames)
        NÃO devem ser somados ao total confirmado.
        """
        # ID passageiro #99 por 2 frames
        noise_dets = sv.Detections(
            xyxy=np.array([[200, 200, 230, 230]], dtype=np.float32),
            confidence=np.array([0.40]),
            tracker_id=np.array([99]),
        )
        for _ in range(2):
            counts = self.counter.update(noise_dets)

        self.assertEqual(counts["confirmed_unique_total"], 0)

    def test_360_turn_immunity(self):
        """
        Em um giro 360°, se os mesmos animais permanecerem na tela por 50 frames,
        o total confirmado deve registrar apenas a quantidade real de animais,
        sem duplicar contagens.
        """
        # 3 animais (#1, #2, #3)
        xyxy = np.array([
            [100, 100, 150, 150],
            [300, 300, 350, 350],
            [500, 500, 550, 550]
        ], dtype=np.float32)
        dets = sv.Detections(
            xyxy=xyxy,
            confidence=np.array([0.9, 0.88, 0.92]),
            tracker_id=np.array([1, 2, 3]),
        )

        # 50 frames de giro contínuo
        for _ in range(50):
            counts = self.counter.update(dets)

        self.assertEqual(counts["active_in_frame"], 3)
        self.assertEqual(counts["confirmed_unique_total"], 3)

    def test_persistence_resets_when_id_disappears(self):
        """
        A persistência é consecutiva: se o ID some do frame, o streak zera e o
        animal só é confirmado após N frames consecutivos novamente.
        """
        xyxy = np.array([[100, 100, 150, 150]], dtype=np.float32)
        dets = sv.Detections(
            xyxy=xyxy,
            confidence=np.array([0.85]),
            tracker_id=np.array([7]),
        )

        # 4 frames consecutivos (abaixo do limiar de 5 do setUp)
        for _ in range(4):
            self.counter.update(dets)

        # Um frame sem o animal zera a persistência
        self.counter.update(sv.Detections.empty())

        # Mais 4 frames: ainda não confirma
        for _ in range(4):
            counts = self.counter.update(dets)
        self.assertEqual(counts["confirmed_unique_total"], 0)

        # No 5º frame consecutivo após o reset, confirma
        counts = self.counter.update(dets)
        self.assertEqual(counts["confirmed_unique_total"], 1)

    def test_streak_tolerance_keeps_persistence_across_short_gaps(self):
        """
        Com STREAK_GAP_TOLERANCE > 0, uma falha curta de detecção não zera a
        persistência: o ByteTrack reativa o mesmo ID e o animal ainda confirma.
        """
        counter = CattleCounter(
            frame_width=self.width,
            frame_height=self.height,
            min_persistence=5,
            streak_gap_tolerance=2,
        )
        dets = sv.Detections(
            xyxy=np.array([[100, 100, 150, 150]], dtype=np.float32),
            confidence=np.array([0.85]),
            tracker_id=np.array([7]),
        )

        for _ in range(4):
            counter.update(dets)

        # 2 frames sem o ID (dentro da tolerância)
        counter.update(sv.Detections.empty())
        counter.update(sv.Detections.empty())

        # O 5º frame observado confirma o animal
        counts = counter.update(dets)
        self.assertEqual(counts["confirmed_unique_total"], 1)

    def test_static_overlay_discarded_from_total(self):
        """
        Um objeto fixo na tela (marca d'água) confirma pela persistência, mas não
        pode entrar no total: o centro da caixa não se desloca com a câmera.
        Um animal que se move continua contado.
        """
        counter = CattleCounter(
            frame_width=self.width,
            frame_height=self.height,
            min_persistence=5,
            static_max_spread=10,
            static_min_frames=20,
        )
        fixed = sv.Detections(
            xyxy=np.array([[300, 300, 350, 350]], dtype=np.float32),
            confidence=np.array([0.40]),
            tracker_id=np.array([1]),
        )

        # 25 frames no mesmo pixel: ID fixo na tela
        for _ in range(25):
            counter.update(fixed)

        self.assertEqual(len(counter.confirmed_unique_ids), 1)
        self.assertEqual(counter.static_track_ids(), {1})
        self.assertEqual(counter.unique_total(), 0)

        # Um segundo ID que anda 8 px por frame é um animal e permanece
        for step in range(25):
            moving = sv.Detections(
                xyxy=np.array(
                    [[100 + 8 * step, 100, 150 + 8 * step, 150]], dtype=np.float32
                ),
                confidence=np.array([0.80]),
                tracker_id=np.array([2]),
            )
            counter.update(moving)

        self.assertEqual(counter.static_track_ids(), {1})
        self.assertEqual(counter.unique_total(), 1)

    def test_hud_rendering(self):
        """Garante que a renderização do HUD não corrompe o frame ou dimensões."""
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        counts = {
            "active_in_frame": 12,
            "confirmed_unique_total": 45,
            "line_in": 10,
            "line_out": 2,
        }
        hud_frame = draw_hud(
            frame=frame,
            counts=counts,
            current_frame=150,
            total_frames=900,
            current_fps=28.5,
            enable_linezone=True,
        )
        self.assertEqual(hud_frame.shape, (self.height, self.width, 3))
        # Verifica se a região do HUD possui pixels desenhados
        self.assertTrue(np.any(hud_frame[:85, :] > 0))


class TestDetectorSlicing(unittest.TestCase):
    @unittest.skipUnless(
        Path(config.MODEL_WEIGHTS).exists(),
        f"Modelo especializado não encontrado em {config.MODEL_WEIGHTS}",
    )
    def test_slicing_returns_empty_detections_on_black_frame(self):
        """Garante que o SAHI está configurado e devolve sv.Detections sem erro."""
        from src.detector import CattleDetector

        detector = CattleDetector(use_slicing=True)
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        detections = detector.detect(frame)

        self.assertIsInstance(detections, sv.Detections)
        self.assertEqual(len(detections), 0)


if __name__ == "__main__":
    unittest.main()
