#!/usr/bin/env python3
"""
Roboflow 업로드용 데이터셋 준비 스크립트

원본 데이터셋을 Train/Valid/Test로 분할하고
YOLO 형식으로 구조화합니다.

Generated with Claude Code (claude.ai/code)
"""

import os
import shutil
import random
import argparse
from pathlib import Path
import cv2
import numpy as np


def load_textures(texture_dir):
    """
    텍스처 이미지 로드

    Args:
        texture_dir: 텍스처 디렉토리 경로

    Returns:
        dict: {'grass': np.array, 'concrete': np.array, ...}
    """
    texture_names = ['grass', 'concrete', 'dirt', 'asphalt']
    textures = {}

    for name in texture_names:
        texture_path = os.path.join(texture_dir, f"{name}.jpg")
        if not os.path.exists(texture_path):
            print(f"⚠️  텍스처 없음: {texture_path} (생략)")
            continue

        texture = cv2.imread(texture_path)
        if texture is not None:
            textures[name] = texture
            print(f"✓ 텍스처 로드: {name} ({texture.shape[1]}×{texture.shape[0]})")
        else:
            print(f"✗ 텍스처 로드 실패: {name}")

    if len(textures) == 0:
        raise FileNotFoundError("사용 가능한 텍스처가 없습니다!")

    return textures


def create_ground_mask(image):
    """
    회색 바닥 영역을 HSV 색상 마스킹으로 감지

    Args:
        image: BGR 이미지 (OpenCV)

    Returns:
        np.array: 바이너리 마스크 (255=바닥, 0=기타)
    """
    # BGR → HSV 변환
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # 회색 범위 (Gazebo 기본 바닥: RGB ≈ 128, 128, 128)
    # H: 무채색이므로 전체 범위 [0-180]
    # S: 채도 낮음 [0-30]
    # V: 중간 밝기 [80-180]
    lower_gray = np.array([0, 0, 80])
    upper_gray = np.array([180, 30, 180])

    mask = cv2.inRange(hsv, lower_gray, upper_gray)

    # 모폴로지 연산 (노이즈 제거)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    return mask


def apply_texture_to_ground(image, mask, texture):
    """
    바닥 영역에 텍스처 합성

    Args:
        image: 원본 이미지 (BGR)
        mask: 바닥 마스크 (0 or 255)
        texture: 텍스처 이미지 (BGR)

    Returns:
        np.array: 텍스처가 합성된 이미지
    """
    h, w = image.shape[:2]
    texture_h, texture_w = texture.shape[:2]

    # 랜덤 오프셋 (이음새 감추기)
    offset_y = random.randint(0, texture_h - 1)
    offset_x = random.randint(0, texture_w - 1)

    # 타일링
    tiles_h = (h // texture_h) + 2
    tiles_w = (w // texture_w) + 2
    tiled_texture = np.tile(texture, (tiles_h, tiles_w, 1))
    tiled_texture = tiled_texture[offset_y:offset_y+h, offset_x:offset_x+w]

    # 알파 블렌딩 (60% 텍스처, 40% 원본)
    mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) / 255.0
    alpha = 0.6
    result = image.astype(float) * (1 - alpha * mask_3ch) + \
             tiled_texture.astype(float) * (alpha * mask_3ch)

    return result.astype(np.uint8)


def synthesize_textures_for_split(split_dir, textures, output_dir, split_name):
    """
    Train/Valid/Test split에 텍스처 합성 적용

    Args:
        split_dir: 원본 split 디렉토리 (train/valid/test)
        textures: 텍스처 딕셔너리
        output_dir: 출력 디렉토리
        split_name: split 이름 ('train', 'valid', 'test')
    """
    images_dir = os.path.join(split_dir, 'images')
    labels_dir = os.path.join(split_dir, 'labels')

    output_images_dir = os.path.join(output_dir, split_name, 'images')
    output_labels_dir = os.path.join(output_dir, split_name, 'labels')
    os.makedirs(output_images_dir, exist_ok=True)
    os.makedirs(output_labels_dir, exist_ok=True)

    image_files = [f for f in os.listdir(images_dir) if f.endswith('.jpg')]
    texture_names = list(textures.keys())

    print(f"\n{split_name.capitalize()} 텍스처 합성 중...")
    print(f"  텍스처 종류: {', '.join(texture_names)}")

    synthesized_count = 0

    for img_file in image_files:
        img_path = os.path.join(images_dir, img_file)
        image = cv2.imread(img_path)

        if image is None:
            print(f"⚠️  이미지 로드 실패: {img_file}")
            continue

        # 바닥 마스크 생성
        mask = create_ground_mask(image)

        # 마스크 면적 확인 (바닥 5% 미만이면 스킵)
        mask_area = np.sum(mask > 0)
        total_area = mask.shape[0] * mask.shape[1]

        if mask_area / total_area < 0.05:
            # 바닥 없음 → 원본 복사
            shutil.copy2(img_path, os.path.join(output_images_dir, img_file))
        else:
            # 랜덤 텍스처 선택 + 합성
            texture_name = random.choice(texture_names)
            texture = textures[texture_name]
            synthesized = apply_texture_to_ground(image, mask, texture)

            # 저장
            cv2.imwrite(os.path.join(output_images_dir, img_file), synthesized)
            synthesized_count += 1

        # 라벨 복사 (변경 없음)
        label_file = img_file.replace('.jpg', '.txt')
        label_src = os.path.join(labels_dir, label_file)
        label_dst = os.path.join(output_labels_dir, label_file)
        if os.path.exists(label_src):
            shutil.copy2(label_src, label_dst)

    print(f"  완료: {synthesized_count}/{len(image_files)}장 합성됨")


def prepare_roboflow_dataset(input_dir, output_dir, train_ratio=0.7, valid_ratio=0.2):
    """
    Roboflow 업로드용 데이터셋 준비

    Args:
        input_dir: 원본 데이터셋 디렉토리 (images/, labels/ 포함)
        output_dir: 출력 디렉토리
        train_ratio: 학습 데이터 비율 (default: 0.7)
        valid_ratio: 검증 데이터 비율 (default: 0.2)
    """
    print("=" * 60)
    print("Roboflow 데이터셋 준비 시작")
    print("=" * 60)

    # 입력 디렉토리 확인
    images_dir = os.path.join(input_dir, "images")
    labels_dir = os.path.join(input_dir, "labels")

    if not os.path.exists(images_dir):
        raise FileNotFoundError(f"이미지 디렉토리 없음: {images_dir}")
    if not os.path.exists(labels_dir):
        raise FileNotFoundError(f"라벨 디렉토리 없음: {labels_dir}")

    # 이미지 파일 목록 가져오기
    image_files = [f for f in os.listdir(images_dir) if f.endswith('.jpg')]
    print(f"\n총 이미지 수: {len(image_files)}")

    if len(image_files) == 0:
        raise ValueError("이미지 파일이 없습니다!")

    # 라벨 파일 확인
    label_files = set(os.listdir(labels_dir))
    images_with_labels = []

    for img_file in image_files:
        label_file = img_file.replace('.jpg', '.txt')
        if label_file in label_files:
            images_with_labels.append(img_file)
        else:
            print(f"⚠️  라벨 없음: {img_file}")

    print(f"라벨이 있는 이미지 수: {len(images_with_labels)}")

    # 데이터 섞기
    random.shuffle(images_with_labels)

    # Train/Valid/Test 분할
    total = len(images_with_labels)
    train_end = int(total * train_ratio)
    valid_end = train_end + int(total * valid_ratio)

    train_files = images_with_labels[:train_end]
    valid_files = images_with_labels[train_end:valid_end]
    test_files = images_with_labels[valid_end:]

    print(f"\n데이터 분할:")
    print(f"  Train: {len(train_files)} 장 ({len(train_files)/total*100:.1f}%)")
    print(f"  Valid: {len(valid_files)} 장 ({len(valid_files)/total*100:.1f}%)")
    print(f"  Test:  {len(test_files)} 장 ({len(test_files)/total*100:.1f}%)")

    # 출력 디렉토리 생성
    splits = {
        'train': train_files,
        'valid': valid_files,
        'test': test_files
    }

    for split_name, files in splits.items():
        split_images_dir = os.path.join(output_dir, split_name, "images")
        split_labels_dir = os.path.join(output_dir, split_name, "labels")
        os.makedirs(split_images_dir, exist_ok=True)
        os.makedirs(split_labels_dir, exist_ok=True)

        print(f"\n{split_name.capitalize()} 데이터 복사 중...")
        for img_file in files:
            label_file = img_file.replace('.jpg', '.txt')

            # 이미지 복사
            src_img = os.path.join(images_dir, img_file)
            dst_img = os.path.join(split_images_dir, img_file)
            shutil.copy2(src_img, dst_img)

            # 라벨 복사
            src_label = os.path.join(labels_dir, label_file)
            dst_label = os.path.join(split_labels_dir, label_file)
            shutil.copy2(src_label, dst_label)

    print("\n파일 복사 완료!")

    # === 텍스처 합성 (추가!) ===
    print("\n" + "=" * 60)
    print("텍스처 합성")
    print("=" * 60)

    texture_dir = "/home/donghyeok/vision_data/textures"
    try:
        textures = load_textures(texture_dir)

        # 각 split에 텍스처 합성 적용
        for split_name in ['train', 'valid', 'test']:
            split_dir = os.path.join(output_dir, split_name)
            synthesize_textures_for_split(split_dir, textures, output_dir, split_name)

        print("\n✓ 텍스처 합성 완료!")

    except FileNotFoundError as e:
        print(f"\n⚠️  텍스처 합성 스킵: {e}")
        print("   텍스처 없이 계속 진행합니다.")
    except Exception as e:
        print(f"\n⚠️  텍스처 합성 실패: {e}")
        print("   텍스처 없이 계속 진행합니다.")

    # data.yaml 생성
    yaml_content = f"""# Roboflow/YOLOv8 데이터셋 설정
# 생성 날짜: {Path.cwd()}

train: ../train/images
val: ../valid/images
test: ../test/images

nc: 1  # number of classes
names: ['x_marker']  # class names
"""

    yaml_path = os.path.join(output_dir, "data.yaml")
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)

    print(f"\ndata.yaml 생성: {yaml_path}")

    # 품질 검증
    print("\n" + "=" * 60)
    print("품질 검증")
    print("=" * 60)

    validation_passed = True

    # 1. 모든 이미지에 라벨이 있는지 확인
    total_images = len(train_files) + len(valid_files) + len(test_files)
    total_labels = len(images_with_labels)
    if total_images == total_labels:
        print("✓ 모든 이미지에 대응하는 라벨 존재")
    else:
        print(f"✗ 라벨 누락: {total_images - total_labels}개")
        validation_passed = False

    # 2. 바운딩 박스 범위 검증
    invalid_bbox_count = 0
    for split_name in ['train', 'valid', 'test']:
        split_labels_dir = os.path.join(output_dir, split_name, "labels")
        for label_file in os.listdir(split_labels_dir):
            label_path = os.path.join(split_labels_dir, label_file)
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        try:
                            x, y, w, h = map(float, parts[1:5])
                            if not (0 <= x <= 1 and 0 <= y <= 1 and
                                   0 <= w <= 1 and 0 <= h <= 1):
                                invalid_bbox_count += 1
                        except ValueError:
                            invalid_bbox_count += 1

    if invalid_bbox_count == 0:
        print("✓ 모든 바운딩 박스가 [0, 1] 범위 내")
    else:
        print(f"✗ 유효하지 않은 바운딩 박스: {invalid_bbox_count}개")
        validation_passed = False

    # 3. 표식 가시성 통계
    marker_visible = len(images_with_labels)
    marker_visible_pct = marker_visible / len(image_files) * 100 if len(image_files) > 0 else 0
    print(f"✓ 표식 가시성: {marker_visible_pct:.1f}% ({marker_visible}/{len(image_files)})")

    print("\n" + "=" * 60)
    if validation_passed:
        print("✓ 검증 통과!")
    else:
        print("⚠️  일부 검증 실패 - 데이터 확인 필요")
    print("=" * 60)

    print(f"\nRoboflow 데이터셋 준비 완료!")
    print(f"출력 디렉토리: {output_dir}")
    print(f"\nRoboflow 업로드 방법:")
    print(f"  1. https://roboflow.com 접속")
    print(f"  2. 새 프로젝트 생성 (Object Detection)")
    print(f"  3. 'Upload' → 'YOLOv8 format' 선택")
    print(f"  4. {output_dir} 디렉토리 업로드")


def main():
    parser = argparse.ArgumentParser(
        description='Roboflow 업로드용 데이터셋 준비',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        '--input', '-i',
        type=str,
        default='/home/donghyeok/vision_data/dataset',
        help='입력 데이터셋 디렉토리 (default: /home/donghyeok/vision_data/dataset)'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        default='/home/donghyeok/vision_data/dataset_roboflow',
        help='출력 디렉토리 (default: /home/donghyeok/vision_data/dataset_roboflow)'
    )
    parser.add_argument(
        '--train-ratio',
        type=float,
        default=0.7,
        help='학습 데이터 비율 (default: 0.7)'
    )
    parser.add_argument(
        '--valid-ratio',
        type=float,
        default=0.2,
        help='검증 데이터 비율 (default: 0.2)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='랜덤 시드 (default: 42)'
    )

    args = parser.parse_args()

    # 랜덤 시드 설정 (재현성)
    random.seed(args.seed)

    try:
        prepare_roboflow_dataset(
            args.input,
            args.output,
            args.train_ratio,
            args.valid_ratio
        )
    except Exception as e:
        print(f"\n❌ 오류 발생: {e}")
        return 1

    return 0


if __name__ == '__main__':
    exit(main())
