# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved

from torchvision.datasets import MNIST
import xml.etree.ElementTree as ET
from zipfile import ZipFile
import argparse
import tarfile
import shutil
import gdown
import uuid
import json
import os
import urllib.request
import urllib.error

from wilds.datasets.camelyon17_dataset import Camelyon17Dataset
from wilds.datasets.fmow_dataset import FMoWDataset


# utils #######################################################################

def stage_path(data_dir, name):
    full_path = os.path.join(data_dir, name)

    if not os.path.exists(full_path):
        os.makedirs(full_path)

    return full_path


def _download_file(url, dst):
    """Download URL to dst; use gdown only for Google Drive links."""
    try:
        if "drive.google.com" in url:
            gdown.download(url, dst, quiet=False)
        else:
            print(f"Downloading...\nFrom: {url}\nTo: {dst}")
            urllib.request.urlretrieve(url, dst)
    except (urllib.error.URLError, urllib.error.HTTPError, OSError) as e:
        raise RuntimeError(f"Failed to download URL: {url}\nReason: {e}") from e


def _read_file_prefix(dst, n_bytes=512):
    try:
        with open(dst, "rb") as f:
            return f.read(n_bytes)
    except OSError:
        return b""


def _looks_like_text_error(prefix_bytes):
    if not prefix_bytes:
        return False
    # Strip UTF-8 BOM if present.
    if prefix_bytes.startswith(b"\xef\xbb\xbf"):
        prefix_bytes = prefix_bytes[3:]
    text = prefix_bytes.decode("utf-8", errors="ignore").lower()
    error_markers = ("<html", "<!doctype", "<?xml", "<error", "authentication", "forbidden", "denied")
    return any(m in text for m in error_markers)


def _extract_archive(dst):
    if dst.endswith(".tar.gz"):
        with tarfile.open(dst, "r:gz") as tar:
            tar.extractall(os.path.dirname(dst))
        return

    if dst.endswith(".tar"):
        with tarfile.open(dst, "r:") as tar:
            tar.extractall(os.path.dirname(dst))
        return

    if dst.endswith(".zip"):
        with ZipFile(dst, "r") as zf:
            zf.extractall(os.path.dirname(dst))
        return

    raise ValueError(f"Unsupported archive format for: {dst}")


def _load_if_terra_annotation_json(path):
    """Return parsed JSON if path looks like Terra/CCT annotation schema."""
    try:
        with open(path, "r") as f:
            data = json.load(f)
        if isinstance(data, dict) and all(k in data for k in ("images", "annotations", "categories")):
            if isinstance(data["images"], list) and isinstance(data["annotations"], list):
                return data
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        pass
    return None


def _find_terra_annotation_json(full_path):
    """Find Terra annotation JSON across legacy and current archive layouts."""
    direct_candidates = [
        os.path.join(full_path, "caltech_images_20210113.json"),
        os.path.join(full_path, "caltech_camera_traps.json"),
        os.path.join(full_path, "eccv_18_annotations", "caltech_images_20210113.json"),
        os.path.join(full_path, "eccv_18_annotations", "caltech_camera_traps.json"),
    ]
    for candidate in direct_candidates:
        data = _load_if_terra_annotation_json(candidate)
        if data is not None:
            return candidate, data

    # Fallback: recursive search for any json matching CCT schema.
    for root, _, files in os.walk(full_path):
        for fname in files:
            if not fname.endswith(".json"):
                continue
            path = os.path.join(root, fname)
            data = _load_if_terra_annotation_json(path)
            if data is not None:
                return path, data

    searched = ", ".join(direct_candidates)
    raise FileNotFoundError(
        "Could not find Terra Incognita annotation JSON after download/extract.\n"
        f"Tried direct paths: {searched}\n"
        "Also recursively scanned for a JSON containing keys: images/annotations/categories."
    )


def download_and_extract(url, dst, remove=True):
    _download_file(url, dst)

    try:
        _extract_archive(dst)
    except (tarfile.ReadError, OSError) as e:
        prefix = _read_file_prefix(dst)
        if _looks_like_text_error(prefix):
            preview = prefix.decode("utf-8", errors="ignore").strip().replace("\n", " ")[:220]
            raise RuntimeError(
                f"Downloaded file is not a valid archive (likely remote error page).\n"
                f"URL: {url}\nDST: {dst}\nPreview: {preview}"
            ) from e
        raise RuntimeError(
            f"Failed to extract archive: {dst} from {url}. "
            f"Downloaded file may be corrupted or the remote URL may have changed."
        ) from e

    if remove:
        os.remove(dst)


def download_and_extract_with_fallback(urls, dst, remove=True):
    """Try multiple mirrors until one succeeds."""
    last_error = None
    for i, url in enumerate(urls):
        try:
            download_and_extract(url, dst, remove=remove)
            if i > 0:
                print(f"Succeeded with fallback mirror #{i+1}: {url}")
            return
        except Exception as e:
            last_error = e
            print(f"Mirror failed ({i+1}/{len(urls)}): {url}\n  -> {e}")
            if os.path.exists(dst):
                try:
                    os.remove(dst)
                except OSError:
                    pass
    raise RuntimeError(
        "All mirrors failed for download.\n"
        f"Destination: {dst}\n"
        f"Last error: {last_error}"
    )


# VLCS ########################################################################

# Slower, but builds dataset from the original sources
#
# def download_vlcs(data_dir):
#     full_path = stage_path(data_dir, "VLCS")
#
#     tmp_path = os.path.join(full_path, "tmp/")
#     if not os.path.exists(tmp_path):
#         os.makedirs(tmp_path)
#
#     with open("domainbed/misc/vlcs_files.txt", "r") as f:
#         lines = f.readlines()
#         files = [line.strip().split() for line in lines]
#
#     download_and_extract("http://pjreddie.com/media/files/VOCtrainval_06-Nov-2007.tar",
#                          os.path.join(tmp_path, "voc2007_trainval.tar"))
#
#     download_and_extract("https://drive.google.com/uc?id=1I8ydxaAQunz9R_qFFdBFtw6rFTUW9goz",
#                          os.path.join(tmp_path, "caltech101.tar.gz"))
#
#     download_and_extract("http://groups.csail.mit.edu/vision/Hcontext/data/sun09_hcontext.tar",
#                          os.path.join(tmp_path, "sun09_hcontext.tar"))
#
#     tar = tarfile.open(os.path.join(tmp_path, "sun09.tar"), "r:")
#     tar.extractall(tmp_path)
#     tar.close()
#
#     for src, dst in files:
#         class_folder = os.path.join(data_dir, dst)
#
#         if not os.path.exists(class_folder):
#             os.makedirs(class_folder)
#
#         dst = os.path.join(class_folder, uuid.uuid4().hex + ".jpg")
#
#         if "labelme" in src:
#             # download labelme from the web
#             gdown.download(src, dst, quiet=False)
#         else:
#             src = os.path.join(tmp_path, src)
#             shutil.copyfile(src, dst)
#
#     shutil.rmtree(tmp_path)


def download_vlcs(data_dir):
    # Original URL: http://www.eecs.qmul.ac.uk/~dl307/project_iccv2017
    full_path = stage_path(data_dir, "VLCS")

    download_and_extract("https://drive.google.com/uc?id=1skwblH1_okBwxWxmRsp9_qi15hyPpxg8",
                         os.path.join(data_dir, "VLCS.tar.gz"))


# MNIST #######################################################################

def download_mnist(data_dir):
    # Original URL: http://yann.lecun.com/exdb/mnist/
    full_path = stage_path(data_dir, "MNIST")
    MNIST(full_path, download=True)


# PACS ########################################################################

def download_pacs(data_dir):
    # Original URL: http://www.eecs.qmul.ac.uk/~dl307/project_iccv2017
    full_path = stage_path(data_dir, "PACS")

    download_and_extract("https://drive.google.com/uc?id=1JFr8f805nMUelQWWmfnJR3y4_SYoN5Pd",
                         os.path.join(data_dir, "PACS.zip"))

    os.rename(os.path.join(data_dir, "kfold"),
              full_path)


# Office-Home #################################################################

def download_office_home(data_dir):
    # Original URL: http://hemanthdv.org/OfficeHome-Dataset/
    full_path = stage_path(data_dir, "office_home")

    download_and_extract("https://drive.google.com/file/d/0B81rNlvomiwed0V1YUxQdC1uOTg/view?resourcekey=0-2SNWq0CDAuWOBRRBL7ZZsw",
                         os.path.join(data_dir, "office_home.zip"))

    os.rename(os.path.join(data_dir, "OfficeHomeDataset_10072016"),
              full_path)


# DomainNET ###################################################################

def download_domain_net(data_dir):
    # Original URL: http://ai.bu.edu/M3SDA/
    full_path = stage_path(data_dir, "domain_net")

    urls = [
        "http://csr.bu.edu/ftp/visda/2019/multi-source/groundtruth/clipart.zip",
        "http://csr.bu.edu/ftp/visda/2019/multi-source/infograph.zip",
        "http://csr.bu.edu/ftp/visda/2019/multi-source/groundtruth/painting.zip",
        "http://csr.bu.edu/ftp/visda/2019/multi-source/quickdraw.zip",
        "http://csr.bu.edu/ftp/visda/2019/multi-source/real.zip",
        "http://csr.bu.edu/ftp/visda/2019/multi-source/sketch.zip"
    ]

    for url in urls:
        download_and_extract(url, os.path.join(full_path, url.split("/")[-1]))

    with open("domainbed/misc/domain_net_duplicates.txt", "r") as f:
        for line in f.readlines():
            try:
                os.remove(os.path.join(full_path, line.strip()))
            except OSError:
                pass


# TerraIncognita ##############################################################

def download_terra_incognita(data_dir):
    # Original URL: https://beerys.github.io/CaltechCameraTraps/
    # New URL: http://lila.science/datasets/caltech-camera-traps

    full_path = stage_path(data_dir, "terra_incognita")

    image_dst = os.path.join(full_path, "terra_incognita_images.tar.gz")
    image_urls = [
        # Legacy Azure endpoint (can return 403 now).
        "https://lilablobssc.blob.core.windows.net/caltechcameratraps/eccv_18_all_images_sm.tar.gz",
        # Current public LILA mirror.
        "https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/eccv_18_all_images_sm.tar.gz",
    ]
    download_and_extract_with_fallback(image_urls, image_dst)

    anno_dst = os.path.join(full_path, "caltech_camera_traps_annotations.tar.gz")
    anno_urls = [
        # Legacy labels package.
        "https://lilablobssc.blob.core.windows.net/caltechcameratraps/labels/caltech_camera_traps.json.zip",
        # Current public LILA annotation package.
        "https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/eccv_18_annotations.tar.gz",
    ]
    download_and_extract_with_fallback(anno_urls, anno_dst)

    include_locations = ["38", "46", "100", "43"]

    include_categories = [
        "bird", "bobcat", "cat", "coyote", "dog", "empty", "opossum", "rabbit",
        "raccoon", "squirrel"
    ]

    images_folder = os.path.join(full_path, "eccv_18_all_images_sm/")
    # Different mirrors/package versions may use different annotation filenames.
    annotations_file, data = _find_terra_annotation_json(full_path)
    destination_folder = full_path

    stats = {}

    if not os.path.exists(destination_folder):
        os.mkdir(destination_folder)

    category_dict = {}
    for item in data['categories']:
        category_dict[item['id']] = item['name']

    for image in data['images']:
        image_location = image['location']

        if image_location not in include_locations:
            continue

        loc_folder = os.path.join(destination_folder,
                                  'location_' + str(image_location) + '/')

        if not os.path.exists(loc_folder):
            os.mkdir(loc_folder)

        image_id = image['id']
        image_fname = image['file_name']

        for annotation in data['annotations']:
            if annotation['image_id'] == image_id:
                if image_location not in stats:
                    stats[image_location] = {}

                category = category_dict[annotation['category_id']]

                if category not in include_categories:
                    continue

                if category not in stats[image_location]:
                    stats[image_location][category] = 0
                else:
                    stats[image_location][category] += 1

                loc_cat_folder = os.path.join(loc_folder, category + '/')

                if not os.path.exists(loc_cat_folder):
                    os.mkdir(loc_cat_folder)

                dst_path = os.path.join(loc_cat_folder, image_fname)
                src_path = os.path.join(images_folder, image_fname)

                shutil.copyfile(src_path, dst_path)

    shutil.rmtree(images_folder)
    if os.path.exists(annotations_file):
        os.remove(annotations_file)
    extracted_anno_dir = os.path.join(full_path, "eccv_18_annotations")
    if os.path.isdir(extracted_anno_dir):
        shutil.rmtree(extracted_anno_dir)


# SVIRO #################################################################

def download_sviro(data_dir):
    # Original URL: https://sviro.kl.dfki.de
    full_path = stage_path(data_dir, "sviro")

    download_and_extract("https://sviro.kl.dfki.de/?wpdmdl=1731",
                         os.path.join(data_dir, "sviro_grayscale_rectangle_classification.zip"))

    os.rename(os.path.join(data_dir, "SVIRO_DOMAINBED"),
              full_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Download datasets')
    parser.add_argument('--data_dir', type=str, required=True)
    args = parser.parse_args()

    # download_mnist(args.data_dir)
    # download_pacs(args.data_dir)
    download_office_home(args.data_dir)
    # download_domain_net(args.data_dir)
    # download_vlcs(args.data_dir)
    #download_terra_incognita(args.data_dir)
    # download_sviro(args.data_dir)
    # Camelyon17Dataset(root_dir=args.data_dir, download=True)
    # FMoWDataset(root_dir=args.data_dir, download=True)

