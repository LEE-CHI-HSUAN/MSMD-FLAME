#!/usr/bin/env python3
"""Run FLAME Head Tracker's per-frame FLAME fitting without MICA.

This optional adapter uses the tracker's DECA initialization and landmark-based
FLAME fit, but replaces MICA identity shape with DECA's 100D shape padded to the
tracker's 300D FLAME shape. Identity shape is saved for inspection and excluded
from MSMD's 106D style input. DECA requires its own accepted MPG license.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tracker_root', type=Path, required=True)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--flame_model', type=Path, required=True)
    parser.add_argument('--landmark_embedding', type=Path, required=True)
    parser.add_argument('--texture_model', type=Path, required=True)
    parser.add_argument('--face_landmarker', type=Path, required=True)
    parser.add_argument('--face_parser_checkpoint', type=Path, required=True)
    parser.add_argument('--template_mesh', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--no_realign', action='store_true')
    parser.add_argument('--deca_license_accepted', action='store_true',
                        help='Confirm DECA MPG terms were accepted for this non-commercial research use')
    args = parser.parse_args()

    required = [args.video, args.tracker_root, args.flame_model,
                args.landmark_embedding, args.texture_model, args.face_landmarker,
                args.face_parser_checkpoint, args.template_mesh]
    if any(not p.exists() for p in required):
        parser.error('One or more required video, tracker, or model asset paths do not exist')
    if not args.deca_license_accepted:
        parser.error('This adapter uses DECA code and weights. Pass --deca_license_accepted only after accepting the DECA MPG license.')
    if args.batch_size < 1:
        parser.error('--batch_size must be positive')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error('Output directory must be empty')

    import cv2
    import numpy as np
    import torch
    # The upstream tracker's visualization helper still uses np.int.
    np.int = int
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        parser.error('CUDA was requested but unavailable in the tracker environment')

    tracker_root = args.tracker_root.resolve()
    sys.path.insert(0, str(tracker_root))
    os.chdir(tracker_root)
    if not (tracker_root / 'models/deca_model.tar').is_file():
        parser.error(f'DECA checkpoint not found: {tracker_root / "models/deca_model.tar"}')

    # The FLAME fit only needs an identity shape initializer. MICA is neither
    # loaded nor called; DECA's shape is zero-padded to the tracker's 300D size.
    import types
    mica_stub = types.ModuleType('utils.mica_inference_utils')
    mica_stub.create_mica_model = lambda device: None
    mica_stub.get_shape_code_from_mica = lambda *unused, **kwargs: (_ for _ in ()).throw(
        RuntimeError('MICA must not be called by this adapter'))
    sys.modules['utils.mica_inference_utils'] = mica_stub

    import tracker_base
    from submodules.face_parsing.model import BiSeNet
    from torchvision.transforms import transforms

    # We already have MediaPipe's 68 landmarks by the time DECA is called.
    # Avoid loading DECA's separate FAN detector and use those landmarks for its
    # standard kpt68 crop instead.
    deca_module = sys.modules.get('submodules.decalib.deca')
    if deca_module is not None:
        deca_module.FAN = lambda: None

    # Tracker uses MediaPipe exclusively; skip constructing unused FAN weights.
    tracker_base.face_alignment.FaceAlignment = lambda *unused, **kwargs: None

    class DeviceFaceParsing:
        def __init__(self, model_path):
            self.parsing_net = BiSeNet(n_classes=19).to(args.device).eval()
            weights = torch.load(model_path, map_location=args.device, weights_only=False)
            self.parsing_net.load_state_dict(weights)
            self.to_tensor = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406),
                                     (0.229, 0.224, 0.225)),
            ])

        @torch.no_grad()
        def run(self, image):
            image = cv2.resize(image, (512, 512))
            tensor = self.to_tensor(image).unsqueeze(0).to(args.device)
            return self.parsing_net(tensor)[0].squeeze(0).argmax(0).cpu().numpy()

    tracker_base.FaceParsing = DeviceFaceParsing
    tracker_base.create_mica_model = lambda device: None

    class LandmarkBBoxDetector:
        def __init__(self, landmarks):
            self.landmarks = np.asarray(landmarks)

        def run(self, image):
            low = self.landmarks[:, :2].min(axis=0)
            high = self.landmarks[:, :2].max(axis=0)
            return [low[0], low[1], high[0], high[1]], 'kpt68'

    def reconstruct_initial_coefficients(self, img, lmks_68):
        """Use DECA initialization and omit MICA identity reconstruction."""
        self.deca.face_detector = LandmarkBBoxDetector(lmks_68)
        code = tracker_base.get_flame_code_from_deca(self.deca, img, self.device)

        def as_numpy(value):
            return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)

        shape = np.zeros((1, self.NUM_SHAPE_COEFFICIENTS), dtype=np.float32)
        shape_code = as_numpy(code['shape']).reshape(1, -1)
        shape[:, :min(shape.shape[1], shape_code.shape[1])] = shape_code[:, :shape.shape[1]]

        expression = np.zeros((1, self.NUM_EXPR_COEFFICIENTS), dtype=np.float32)
        expression_code = as_numpy(code['exp']).reshape(1, -1)
        expression[:, :min(expression.shape[1], expression_code.shape[1])] = expression_code[:, :expression.shape[1]]

        pose = as_numpy(code['pose']).reshape(1, -1)
        if pose.shape[1] < 6:
            raise ValueError(f'DECA returned fewer than six pose coefficients: {pose.shape}')
        texture = np.zeros((1, self.NUM_TEX_COEFFICIENTS), dtype=np.float32)
        texture_code = as_numpy(code['tex']).reshape(1, -1)
        texture[:, :min(texture.shape[1], texture_code.shape[1])] = texture_code[:, :texture.shape[1]]
        return {
            'shape': shape,
            'exp': expression,
            'head_pose': pose[:, :3].astype(np.float32),
            'jaw_pose': pose[:, 3:6].astype(np.float32),
            'tex': texture,
            'light': as_numpy(code['light']).astype(np.float32),
        }

    tracker_base.Tracker.run_reconstruction_models = reconstruct_initial_coefficients

    tracker_cfg = {
        'mediapipe_face_landmarker_v2_path': str(args.face_landmarker.resolve()),
        'flame_model_path': str(args.flame_model.resolve()),
        'flame_lmk_embedding_path': str(args.landmark_embedding.resolve()),
        'tex_space_path': str(args.texture_model.resolve()),
        'face_parsing_model_path': str(args.face_parser_checkpoint.resolve()),
        'template_mesh_file_path': str(args.template_mesh.resolve()),
        'result_img_size': 512,
        'optimize_fov': False,
        'device': args.device,
    }
    tracker = tracker_base.Tracker(tracker_cfg)
    tracker.set_landmark_detector('mediapipe')
    tracker.use_matting = False

    capture = cv2.VideoCapture(str(args.video.resolve()))
    if not capture.isOpened():
        raise ValueError(f'Cannot decode video: {args.video}')
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    reported_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if not np.isfinite(fps) or fps <= 0:
        capture.release()
        raise ValueError(f'Invalid video frame rate: {fps}')

    args.output_dir.mkdir(parents=True, exist_ok=True)
    # OpenCV sometimes reports one extra frame for these MP4 containers.
    preview_frames = {0, max(reported_frames // 2, 0),
                      max(reported_frames - 1, 0), max(reported_frames - 2, 0)}
    preview_dir = args.output_dir / 'preview'
    preview_dir.mkdir()
    # Estimate a stable identity initializer from up to three initial frames,
    # as the tracker's documented video workflow does. No MICA model is used.
    first_frames = []
    for _ in range(min(3, max(1, reported_frames))):
        ok, bgr = capture.read()
        if not ok:
            break
        first_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    shape_codes = []
    for frame in first_frames:
        intermediate = tracker.prepare_intermediate_data_from_image(
            frame, realign=not args.no_realign)
        if intermediate is not None:
            shape_codes.append(intermediate['shape'])
    if not shape_codes:
        capture.release()
        raise RuntimeError('No usable face detected in the initial frames for identity initialization')
    canonical_shape = np.mean(np.concatenate(shape_codes, axis=0), axis=0, keepdims=True).astype(np.float32)
    decoded = failed = 0
    initial_frames = first_frames
    while True:
        frames, start = initial_frames[:args.batch_size], decoded
        initial_frames = initial_frames[args.batch_size:]
        while len(frames) < args.batch_size:
            ok, bgr = capture.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if not frames:
            break
        decoded += len(frames)
        with torch.enable_grad():
            result, valid_indices = tracker.run(
                img=frames,
                realign=not args.no_realign,
                photometric_fitting=False,
                shape_code=canonical_shape,
                temporal_smoothing=True,
            )
        if result is None or valid_indices is None:
            failed += len(frames)
            continue
        for row, relative_index in enumerate(valid_indices.tolist()):
            frame_id = start + relative_index
            save_path = args.output_dir / f'{frame_id}.npz'
            np.savez_compressed(
                save_path,
                shape=result['shape'][row],
                exp=result['exp'][row],
                jaw_pose=result['jaw_pose'][row],
                head_pose=result['head_pose'][row],
                cam=result['cam'][row],
            )
            if frame_id in preview_frames:
                preview = result['img_rendered'][row]
                cv2.imwrite(
                    str(preview_dir / f'{frame_id:06d}.jpg'),
                    cv2.cvtColor(preview, cv2.COLOR_RGB2BGR),
                )
        failed += len(frames) - len(valid_indices)
        print(f'Processed {decoded} frames; fitted {decoded-failed}', flush=True)
    capture.release()
    if not decoded or decoded == failed:
        raise RuntimeError('No usable face frames were reconstructed')

    metadata = {
        'backend': 'FLAME Head Tracker v4.1 landmark-based fitting',
        'tracker_root': str(tracker_root),
        'video': str(args.video.resolve()),
        'video_sha256': sha256(args.video),
        'original_fps': fps,
        'reported_frames': reported_frames,
        'decoded_frames': decoded,
        'fitted_frames': decoded - failed,
        'failed_frames': failed,
        'expression': 'FLAME2020 100D, optimized from detected 2D landmarks',
        'jaw_pose': 'FLAME axis-angle output, initialized by DECA then landmark fitted',
        'identity_shape': 'DECA 100D shape padded with zeros to 300D; MICA not loaded; excluded from MSMD style input',
        'head_pose_note': 'Tracker camera pose is not used as FLAME head pose; separate 6DRepNet output is used downstream.',
        'face_detection': 'Tracker MediaPipe landmarks; one face',
        'realign': not args.no_realign,
        'fitting': 'landmark fitting, temporal smoothing within each batch; no photometric fitting',
        'preview_frames': sorted(p.name for p in preview_dir.glob('*.jpg')),
        'device': args.device,
        'deca_license_acknowledged': True,
        'assets': {
            'flame_model': {'path': str(args.flame_model.resolve()), 'sha256': sha256(args.flame_model)},
            'landmark_embedding': {'path': str(args.landmark_embedding.resolve()), 'sha256': sha256(args.landmark_embedding)},
            'texture_model': {'path': str(args.texture_model.resolve()), 'sha256': sha256(args.texture_model)},
            'deca_model': str((tracker_root / 'models/deca_model.tar').resolve()),
        },
    }
    (args.output_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'FLAME tracker fitted {decoded-failed}/{decoded} frames; wrote {args.output_dir}')


if __name__ == '__main__':
    main()
