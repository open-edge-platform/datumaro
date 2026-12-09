# Copyright (C) 2025 Intel Corporation
#
# SPDX-License-Identifier: MIT

import json
import os
import os.path as osp
import shutil
from functools import partial
from unittest.mock import patch

import numpy as np
import pytest

from datumaro.components.annotation import RotatedBbox
from datumaro.components.dataset import Dataset, StreamDataset
from datumaro.components.dataset_base import DatasetItem
from datumaro.components.environment import Environment
from datumaro.components.errors import PathSeparatorInSubsetNameError
from datumaro.components.importer import DatasetImportError
from datumaro.components.media import Image
from datumaro.plugins.data_formats.datumaro.exporter import DatumaroExporter
from datumaro.plugins.data_formats.datumaro.format import DatumaroPath
from datumaro.plugins.data_formats.datumaro.importer import DatumaroImporter
from tests.utils.test_utils import Dimensions, check_save_and_load, compare_datasets, compare_datasets_strict


class DatumaroFormatTest:
    exporter = DatumaroExporter
    importer = DatumaroImporter
    format = DatumaroImporter.NAME
    ann_ext = DatumaroPath.ANNOTATION_EXT

    def _test_save_and_load(
        self,
        helper_tc,
        source_dataset,
        converter,
        test_dir,
        target_dataset=None,
        importer_args=None,
        compare=compare_datasets_strict,
        stream=False,
        **kwargs,
    ):
        return check_save_and_load(
            helper_tc,
            source_dataset,
            converter,
            test_dir,
            importer=self.importer.NAME,
            target_dataset=target_dataset,
            importer_args=importer_args,
            compare=compare,
            move_save_dir=True,
            stream=stream,
            **kwargs,
        )

    @pytest.mark.parametrize(
        "fxt_dataset, compare, require_media",
        [
            pytest.param(
                "fxt_test_datumaro_format_dataset",
                compare_datasets,
                True,
                id="test_can_save_and_load",
            ),
            pytest.param(
                "fxt_test_datumaro_format_dataset",
                None,
                False,
                id="test_can_save_and_load_with_no_save_media",
            ),
            pytest.param(
                "fxt_test_datumaro_format_video_dataset",
                compare_datasets,
                True,
                id="test_can_save_and_load_video_dataset",
            ),
            pytest.param(
                "fxt_test_datumaro_format_video_dataset",
                None,
                False,
                id="test_can_save_and_load_video_dataset_with_no_save_media",
            ),
            pytest.param(
                "fxt_relative_paths",
                compare_datasets,
                True,
                id="test_relative_paths",
            ),
            pytest.param(
                "fxt_can_save_dataset_with_cjk_categories",
                compare_datasets,
                True,
                id="test_can_save_dataset_with_cjk_categories",
            ),
            pytest.param(
                "fxt_can_save_dataset_with_cyrillic_and_spaces_in_filename",
                compare_datasets_strict,
                True,
                id="test_can_save_dataset_with_cyrillic_and_spaces_in_filename",
            ),
            pytest.param(
                "fxt_can_save_and_load_image_with_arbitrary_extension",
                compare_datasets,
                True,
                id="test_can_save_and_load_image_with_arbitrary_extension",
            ),
            pytest.param(
                "fxt_can_save_and_load_infos",
                compare_datasets_strict,
                True,
                id="test_can_save_and_load_infos",
            ),
            pytest.param(
                "fxt_test_pointscategories_without_positions",
                compare_datasets,
                False,
                id="test_pointscategories_without_positions",
            ),
            pytest.param(
                "fxt_test_pointscategories_with_positions",
                compare_datasets,
                False,
                id="test_pointscategories_with_positions",
            ),
        ],
    )
    @pytest.mark.parametrize("stream", [True, False])
    def test_can_save_and_load(
        self,
        fxt_dataset,
        compare,
        require_media,
        test_dir,
        fxt_import_kwargs,
        fxt_export_kwargs,
        stream,
        helper_tc,
        request,
    ):
        if stream and type(self) is not DatumaroFormatTest:
            # TODO: Remove this skip in the future
            pytest.skip(
                "stream=True is only available for DatumaroFormatTest for now "
                "(It is impossible for test_datumaro_binary_format.py)."
            )

        fxt_dataset = request.getfixturevalue(fxt_dataset)
        self._test_save_and_load(
            helper_tc,
            fxt_dataset,
            partial(self.exporter.convert, save_media=True, stream=stream, **fxt_export_kwargs),
            test_dir,
            compare=compare,
            require_media=require_media,
            importer_args=fxt_import_kwargs,
            stream=stream,
        )

    @pytest.mark.parametrize("require_media", [True, False])
    @pytest.mark.parametrize("stream", [True, False])
    def test_cannot_export_dataset_with_subset_containing_path_separators(
        self,
        fxt_test_datumaro_format_dataset_with_path_separator,
        test_dir,
        fxt_import_kwargs,
        fxt_export_kwargs,
        stream,
        require_media,
        helper_tc,
    ):
        with pytest.raises(PathSeparatorInSubsetNameError):
            self._test_save_and_load(
                helper_tc,
                fxt_test_datumaro_format_dataset_with_path_separator,
                partial(self.exporter.convert, save_media=True, stream=stream, **fxt_export_kwargs),
                test_dir,
                compare=compare_datasets,
                require_media=require_media,
                importer_args=fxt_import_kwargs,
                stream=stream,
            )

    def test_export_video_only_once(
        self,
        fxt_test_datumaro_format_video_dataset: Dataset,
        test_dir,
    ):
        with patch("datumaro.components.media.shutil.copyfile", wraps=shutil.copyfile) as mocked_save:
            fxt_test_datumaro_format_video_dataset.export(test_dir, "datumaro", save_media=True)
            assert mocked_save.call_count == 2  # train/video.avi, test/video.avi

    @pytest.mark.parametrize(
        "fxt_dataset_pair, compare, require_media, dimension",
        [
            pytest.param(
                "fxt_point_cloud_dataset_pair",
                None,
                True,
                Dimensions.dim_3d,
                id="test_can_save_and_load_point_cloud",
            ),
            pytest.param(
                "fxt_legacy_dataset_pair",
                None,
                True,
                Dimensions.dim_2d,
                id="test_can_save_and_load_legacy",
            ),
        ],
    )
    def test_source_target_pair(
        self, fxt_dataset_pair, compare, require_media, dimension, test_dir, helper_tc, request
    ):
        source_dataset, target_dataset = request.getfixturevalue(fxt_dataset_pair)
        self._test_save_and_load(
            helper_tc,
            source_dataset,
            partial(self.exporter.convert, save_media=True),
            test_dir,
            target_dataset,
            compare=compare,
            require_media=require_media,
            dimension=dimension,
        )

    @pytest.mark.parametrize(
        "fxt_dataset",
        ("fxt_test_datumaro_format_dataset", "fxt_test_datumaro_format_video_dataset"),
    )
    def test_can_detect(self, fxt_dataset, test_dir, request):
        fxt_dataset = request.getfixturevalue(fxt_dataset)
        self.exporter.convert(fxt_dataset, save_dir=test_dir)

        detected_formats = Environment().detect_dataset(test_dir)
        assert detected_formats == [self.importer.NAME]

    # Below is testing special cases...
    def test_inplace_save_writes_only_updated_data_with_direct_changes(self, test_dir, helper_tc):
        expected = Dataset.from_iterable(
            [
                DatasetItem(1, subset="a", media=Image.from_numpy(data=np.zeros((3, 2, 3)))),
                DatasetItem(2, subset="a", media=Image.from_numpy(data=np.ones((3, 2, 3)))),
                DatasetItem(2, subset="b", media=Image.from_numpy(data=np.ones((3, 2, 3)))),
            ],
        )

        # generate initial dataset
        dataset = Dataset.from_iterable(
            [
                # modified subset
                DatasetItem(1, subset="a", media=Image.from_numpy(data=np.zeros((3, 2, 3)))),
                # unmodified subset
                DatasetItem(2, subset="b", media=Image.from_numpy(data=np.ones((3, 2, 3)))),
                # removed subset
                DatasetItem(3, subset="c", media=Image.from_numpy(data=np.ones((2, 2, 3)))),
            ],
        )
        dataset.export(test_dir, format=self.format, save_media=True)

        dataset.put(DatasetItem(2, subset="a", media=Image.from_numpy(data=np.ones((3, 2, 3)))))
        dataset.remove(3, "c")
        dataset.save(save_media=True)

        helper_tc.assertEqual(
            {f"a{self.ann_ext}", f"b{self.ann_ext}"},
            set(os.listdir(osp.join(test_dir, "annotations"))),
        )
        helper_tc.assertEqual({"1.jpg", "2.jpg"}, set(os.listdir(osp.join(test_dir, "images", "a"))))
        compare_datasets(
            helper_tc,
            expected,
            Dataset.import_from(test_dir, format=self.format),
            require_media=True,
        )

    def test_inplace_save_writes_only_updated_data_with_transforms(self, test_dir, helper_tc):
        expected = Dataset.from_iterable(
            [
                DatasetItem(2, subset="test"),
                DatasetItem(3, subset="train", media=Image.from_numpy(data=np.ones((2, 2, 3)))),
                DatasetItem(4, subset="test", media=Image.from_numpy(data=np.ones((2, 3, 3)))),
            ],
            media_type=Image,
        )
        dataset = Dataset.from_iterable(
            [
                DatasetItem(1, subset="a"),
                DatasetItem(2, subset="b"),
                DatasetItem(3, subset="c", media=Image.from_numpy(data=np.ones((2, 2, 3)))),
                DatasetItem(4, subset="d", media=Image.from_numpy(data=np.ones((2, 3, 3)))),
            ],
            media_type=Image,
        )

        dataset.export(test_dir, format=self.format, save_media=True)

        dataset.filter("/item[id >= 2]")
        dataset.transform("random_split", splits=(("train", 0.5), ("test", 0.5)), seed=42)
        dataset.save(save_media=True)

        helper_tc.assertEqual({"images", "annotations"}, set(os.listdir(test_dir)))
        helper_tc.assertEqual(
            {f"train{self.ann_ext}", f"test{self.ann_ext}"},
            set(os.listdir(osp.join(test_dir, "annotations"))),
        )
        helper_tc.assertEqual({"3.jpg"}, set(os.listdir(osp.join(test_dir, "images", "train"))))
        helper_tc.assertEqual({"4.jpg"}, set(os.listdir(osp.join(test_dir, "images", "test"))))
        helper_tc.assertEqual({"train", "c", "d", "test"}, set(os.listdir(osp.join(test_dir, "images"))))
        helper_tc.assertEqual(set(), set(os.listdir(osp.join(test_dir, "images", "c"))))
        helper_tc.assertEqual(set(), set(os.listdir(osp.join(test_dir, "images", "d"))))

        compare_datasets(helper_tc, expected, Dataset.import_from(test_dir, format=self.format))

    def test_version_compatibility(self, fxt_wrong_version_dir):
        with pytest.raises(DatasetImportError):
            Dataset.import_from(fxt_wrong_version_dir, "datumaro")

    @pytest.mark.parametrize("stream", [True, False])
    def test_external_media_requires_opt_in(self, test_dir, stream, helper_tc):
        if stream and type(self) is not DatumaroFormatTest:
            pytest.skip("stream=True is only available for DatumaroFormatTest")

        src_dir = osp.join(test_dir, "src")
        Dataset.from_iterable(
            [DatasetItem("a", subset="train", media=Image.from_numpy(data=np.ones((4, 4, 3))))],
        ).export(src_dir, format=self.format, save_media=True)
        source = Dataset.import_from(src_dir, format=self.format)

        # Without save_media, media paths are written as-is, i.e. outside the export dir
        dst_dir = osp.join(test_dir, "dst")
        source.export(dst_dir, format=self.format)

        dataset_cls = StreamDataset if stream else Dataset
        with pytest.raises(Exception) as exc_info:
            list(dataset_cls.import_from(dst_dir, format=self.format))
        assert "escapes base directory" in str(exc_info.value.__cause__)

        actual = dataset_cls.import_from(dst_dir, format=self.format, allow_external_media=True)
        compare_datasets(helper_tc, source, actual, require_media=True)


def test_can_save_rotated_bbox_under_own_key(test_dir):
    source = Dataset.from_iterable(
        [
            DatasetItem(
                "a",
                subset="train",
                annotations=[RotatedBbox(30.5, 30, 40, 20, -30.5, label=0, id=1)],
            )
        ],
        categories=["cat"],
    )
    source.export(test_dir, format=DatumaroImporter.NAME)

    ann_path = osp.join(test_dir, DatumaroPath.ANNOTATIONS_DIR, "train" + DatumaroPath.ANNOTATION_EXT)
    with open(ann_path) as f:
        (ann,) = json.load(f)["items"][0]["annotations"]
    assert ann["type"] == "rotated_bbox"
    assert ann["rotated_bbox"] == [30.5, 30.0, 40.0, 20.0, -30.5]
    assert "points" not in ann
