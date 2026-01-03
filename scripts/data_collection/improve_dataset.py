#!/usr/bin/env python3
"""
데이터셋 품질 개선 스크립트

개선 사항:
1. 텍스처 합성 개선 (이음새 제거, 선명도 향상)
2. 바운딩 박스 재계산 (빨간색 마커 픽셀 기반)
3. 배경 전용 이미지 생성 (마커 제거)
4. 데이터셋 재구성 (Train/Valid/Test 분할)
"""

import cv2
import numpy as np
import os
import random
import shutil
from pathlib import Path


# ============================================================
# 설정
# ============================================================

INPUT_DIR = 'dataset'
OUTPUT_DIR = 'dataset_improved'
TEXTURE_DIR = 'textures'

IMAGE_WIDTH = 320
IMAGE_HEIGHT = 240

# 배경 이미지 비율 (전체의 25%)
BACKGROUND_RATIO = 0.25

# Train/Valid/Test 분할 비율
TRAIN_RATIO = 0.70
VALID_RATIO = 0.20
TEST_RATIO = 0.10


# ============================================================
# 텍스처 로드
# ============================================================

def load_textures():
    """텍스처 이미지 로드"""
    textures = {}
    texture_names = ['grass', 'concrete', 'dirt', 'asphalt']

    for name in texture_names:
        path = os.path.join(TEXTURE_DIR, f'{name}.jpg')
        if os.path.exists(path):
            texture = cv2.imread(path)
            if texture is not None:
                textures[name] = texture
                print(f'  ✓ {name}: {texture.shape[1]}×{texture.shape[0]}')

    return textures


# ============================================================
# 마커 검출
# ============================================================

def detect_marker_mask(image):
    """
    HSV 색공간에서 빨간색 마커 픽셀 검출

    Returns:
        mask: 마커 영역이 255, 배경이 0인 마스크
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # 빨간색 범위 (H: 0~10 또는 170~180)
    # Gazebo의 빨간색 마커에 맞게 조정
    lower_red1 = np.array([0, 80, 80])
    upper_red1 = np.array([15, 255, 255])
    lower_red2 = np.array([165, 80, 80])
    upper_red2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask = cv2.bitwise_or(mask1, mask2)

    # 노이즈 제거
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    return mask


# ============================================================
# 텍스처 합성 (개선됨)
# ============================================================

def apply_texture_seamless(image, marker_mask, texture):
    """
    선명한 텍스처 합성 (이음새 없이)

    - 타일링 대신 텍스처에서 랜덤 크롭
    - alpha=1.0으로 완전 대체
    - 마커 픽셀만 원본 유지
    """
    h, w = image.shape[:2]
    th, tw = texture.shape[:2]

    # 다양한 스케일로 크롭 (1x ~ 4x 확대)
    scale = random.uniform(1.0, 4.0)
    crop_h = int(h * scale)
    crop_w = int(w * scale)

    # 텍스처가 충분히 큰지 확인
    if crop_h > th or crop_w > tw:
        crop_h = min(crop_h, th)
        crop_w = min(crop_w, tw)

    # 랜덤 위치에서 크롭
    max_y = th - crop_h
    max_x = tw - crop_w
    y = random.randint(0, max(0, max_y))
    x = random.randint(0, max(0, max_x))

    cropped = texture[y:y+crop_h, x:x+crop_w]
    resized = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)

    # 마커 마스크 확장 (경계 부드럽게)
    kernel = np.ones((5, 5), np.uint8)
    expanded_mask = cv2.dilate(marker_mask, kernel, iterations=1)

    # 마스크 블러 (부드러운 경계)
    blurred_mask = cv2.GaussianBlur(expanded_mask, (7, 7), 0)
    mask_3ch = cv2.cvtColor(blurred_mask, cv2.COLOR_GRAY2BGR) / 255.0

    # 합성: 텍스처 100% + 마커 영역만 원본
    result = resized.astype(float) * (1 - mask_3ch) + image.astype(float) * mask_3ch

    return result.astype(np.uint8)


# ============================================================
# 바운딩 박스 계산 (픽셀 기반)
# ============================================================

def compute_tight_bbox(image):
    """
    빨간색 마커 픽셀에서 타이트한 바운딩 박스 계산

    Returns:
        (x_center, y_center, width, height) in YOLO format (normalized)
        or None if no marker found
    """
    mask = detect_marker_mask(image)

    # 마커 픽셀 좌표 찾기
    coords = np.column_stack(np.where(mask > 0))

    if len(coords) < 10:  # 최소 픽셀 수
        return None

    y_coords = coords[:, 0]
    x_coords = coords[:, 1]

    y_min, y_max = y_coords.min(), y_coords.max()
    x_min, x_max = x_coords.min(), x_coords.max()

    # YOLO format (normalized)
    h, w = image.shape[:2]
    x_center = ((x_min + x_max) / 2) / w
    y_center = ((y_min + y_max) / 2) / h
    bbox_width = (x_max - x_min + 1) / w
    bbox_height = (y_max - y_min + 1) / h

    # 유효성 검사
    if bbox_width <= 0 or bbox_height <= 0:
        return None
    if bbox_width > 1 or bbox_height > 1:
        return None

    return (x_center, y_center, bbox_width, bbox_height)


# ============================================================
# 배경 전용 이미지 생성
# ============================================================

def create_background_image(image, texture):
    """
    마커를 제거하고 텍스처로 전체를 덮은 배경 이미지 생성
    """
    h, w = image.shape[:2]
    th, tw = texture.shape[:2]

    # 텍스처에서 랜덤 크롭
    scale = random.uniform(1.0, 4.0)
    crop_h = int(h * scale)
    crop_w = int(w * scale)

    if crop_h > th or crop_w > tw:
        crop_h = min(crop_h, th)
        crop_w = min(crop_w, tw)

    max_y = th - crop_h
    max_x = tw - crop_w
    y = random.randint(0, max(0, max_y))
    x = random.randint(0, max(0, max_x))

    cropped = texture[y:y+crop_h, x:x+crop_w]
    resized = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)

    return resized


# ============================================================
# 데이터셋 재구성
# ============================================================

def rebuild_dataset(textures):
    """
    전체 데이터셋 재구성
    """
    input_images_dir = os.path.join(INPUT_DIR, 'images')

    # 출력 디렉토리 생성
    output_dir = Path(OUTPUT_DIR)
    if output_dir.exists():
        shutil.rmtree(output_dir)

    for split in ['train', 'valid', 'test']:
        (output_dir / split / 'images').mkdir(parents=True, exist_ok=True)
        (output_dir / split / 'labels').mkdir(parents=True, exist_ok=True)

    # 입력 이미지 목록
    image_files = sorted([f for f in os.listdir(input_images_dir) if f.endswith('.jpg')])
    total_images = len(image_files)

    print(f'\n총 입력 이미지: {total_images}개')

    # 처리된 데이터 저장
    marker_data = []  # (이미지, 라벨, 파일명)
    background_data = []  # (이미지, 파일명)

    texture_names = list(textures.keys())

    # 1. 마커 이미지 처리
    print('\n[1/4] 마커 이미지 처리 중...')

    for i, img_file in enumerate(image_files):
        img_path = os.path.join(input_images_dir, img_file)
        image = cv2.imread(img_path)

        if image is None:
            continue

        # 마커 마스크 검출
        marker_mask = detect_marker_mask(image)

        # 바운딩 박스 계산
        bbox = compute_tight_bbox(image)

        if bbox is None:
            continue

        # 텍스처 합성
        texture = textures[random.choice(texture_names)]
        textured_image = apply_texture_seamless(image, marker_mask, texture)

        # YOLO 라벨
        label = f'0 {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}'

        marker_data.append((textured_image, label, img_file))

        if (i + 1) % 100 == 0:
            print(f'  {i + 1}/{total_images} 처리됨')

    print(f'  ✓ 마커 이미지: {len(marker_data)}개')

    # 2. 배경 이미지 생성
    print('\n[2/4] 배경 이미지 생성 중...')

    num_background = int(len(marker_data) * BACKGROUND_RATIO / (1 - BACKGROUND_RATIO))

    # 배경 이미지용 원본 샘플 선택
    sample_files = random.sample(image_files, min(num_background, len(image_files)))

    for i, img_file in enumerate(sample_files):
        img_path = os.path.join(input_images_dir, img_file)
        image = cv2.imread(img_path)

        if image is None:
            continue

        # 텍스처로 전체 대체 (마커 제거)
        texture = textures[random.choice(texture_names)]
        bg_image = create_background_image(image, texture)

        # 배경 파일명
        bg_filename = f'background_{i:04d}.jpg'

        background_data.append((bg_image, bg_filename))

        if (i + 1) % 50 == 0:
            print(f'  {i + 1}/{num_background} 생성됨')

    print(f'  ✓ 배경 이미지: {len(background_data)}개')

    # 3. 데이터 분할
    print('\n[3/4] 데이터 분할 중...')

    # 셔플
    random.shuffle(marker_data)
    random.shuffle(background_data)

    # 분할 인덱스 계산
    def split_data(data):
        n = len(data)
        train_end = int(n * TRAIN_RATIO)
        valid_end = train_end + int(n * VALID_RATIO)
        return {
            'train': data[:train_end],
            'valid': data[train_end:valid_end],
            'test': data[valid_end:]
        }

    marker_splits = split_data(marker_data)
    bg_splits = split_data(background_data)

    # 4. 파일 저장
    print('\n[4/4] 파일 저장 중...')

    for split in ['train', 'valid', 'test']:
        images_dir = output_dir / split / 'images'
        labels_dir = output_dir / split / 'labels'

        # 마커 이미지 저장
        for img, label, filename in marker_splits[split]:
            cv2.imwrite(str(images_dir / filename), img)
            label_file = filename.replace('.jpg', '.txt')
            with open(labels_dir / label_file, 'w') as f:
                f.write(label + '\n')

        # 배경 이미지 저장
        for img, filename in bg_splits[split]:
            cv2.imwrite(str(images_dir / filename), img)
            label_file = filename.replace('.jpg', '.txt')
            # 빈 라벨 파일 (마커 없음)
            with open(labels_dir / label_file, 'w') as f:
                pass  # 빈 파일

        marker_count = len(marker_splits[split])
        bg_count = len(bg_splits[split])
        print(f'  {split}: 마커 {marker_count}개 + 배경 {bg_count}개 = {marker_count + bg_count}개')

    # data.yaml 생성
    yaml_content = f"""train: ../train/images
val: ../valid/images
test: ../test/images

nc: 1
names: ['x_marker']
"""
    with open(output_dir / 'data.yaml', 'w') as f:
        f.write(yaml_content)

    print(f'\n✓ data.yaml 생성됨')

    # 통계 출력
    total_marker = sum(len(marker_splits[s]) for s in marker_splits)
    total_bg = sum(len(bg_splits[s]) for s in bg_splits)
    total = total_marker + total_bg

    print('\n' + '='*50)
    print('데이터셋 재구성 완료!')
    print('='*50)
    print(f'총 이미지: {total}개')
    print(f'  - 마커 이미지: {total_marker}개 ({100*total_marker/total:.1f}%)')
    print(f'  - 배경 이미지: {total_bg}개 ({100*total_bg/total:.1f}%)')
    print(f'출력 디렉토리: {OUTPUT_DIR}/')


# ============================================================
# 메인
# ============================================================

def main():
    print('='*50)
    print('데이터셋 품질 개선')
    print('='*50)

    # 텍스처 로드
    print('\n텍스처 로드 중...')
    textures = load_textures()

    if not textures:
        print('오류: 텍스처를 찾을 수 없습니다.')
        return

    # 데이터셋 재구성
    rebuild_dataset(textures)

    print('\n완료!')


if __name__ == '__main__':
    main()
