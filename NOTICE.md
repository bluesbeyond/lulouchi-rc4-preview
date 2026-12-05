# License, third-party notices and disclaimer

Lulouchi is released under [BSD-3-Clause](LICENSE). This covers Lulouchi source and documentation. The third-party portions below retain their upstream notices and terms. Project names identify compatibility or provenance. Their use implies no affiliation, sponsorship or endorsement.

## Apple platform compatibility

Lulouchi is independently maintained. It uses the PyTorch MPS backend, which calls the Metal and Metal Performance Shaders frameworks provided by macOS. Each participating Mac uses its own local macOS installation. Apple, Mac, macOS, Apple silicon, and Metal identify the platform and technologies used. These references are for compatibility information. The applicable Apple terms govern Apple's software and developer tools. The Lulouchi license covers the project's own code and documentation. [Apple's PyTorch MPS documentation](https://developer.apple.com/metal/pytorch/) · [Apple's trademark guidelines](https://www.apple.com/legal/intellectual-property/guidelinesfor3rdparties.html) · [Apple's software licenses](https://www.apple.com/legal/sla/)

## Example code and dependencies

The examples use public upstream releases and installer-provided dependencies. They are provided under the terms of those sources. The [examples index](examples/README.md) gives the exact entry points, source revisions and data downloads. The repository and release assets contain Lulouchi's code and sanitized measurements. Git does not carry copies of datasets, annotations or model weight files.

| Project | Its role and applicable notice |
| --- | --- |
| PyTorch | Core tensor and MPS runtime. PyTorch's own license and bundled notices apply to the installed wheel. [PyTorch v2.7.1 license](https://github.com/pytorch/pytorch/blob/v2.7.1/LICENSE) |
| PyTorch Tutorials | FashionMNIST's `NeuralNetwork` in `examples/native_training/workloads.py` adapts the Quickstart MLP. [Pinned tutorial source](https://github.com/pytorch/tutorials/blob/5277794075fd393cf24f139ac978f96bc06b5aa3/beginner_source/basics/quickstart_tutorial.py) · [Retained BSD-3-Clause notice](LICENSES/PyTorch-Tutorials.txt) |
| TorchVision | Supplies ResNet-50, LR-ASPP, data transforms and FashionMNIST loading. The segmentation adapter follows the upstream criterion for a single output head. [TorchVision v0.22.1](https://github.com/pytorch/vision/tree/v0.22.1) · [Retained BSD-3-Clause notice](LICENSES/TorchVision.txt) |
| DETR | The adapter loads the externally cloned, pinned reference model, augmentations and criterion. [Apache-2.0 upstream license](https://github.com/facebookresearch/detr/blob/29901c51d7fe8712168b8d0d64351170bc0f83e0/LICENSE) |
| YOLOS | The adapter loads the externally cloned, pinned upstream model and criterion. YOLOS also credits DETR, DeiT, DINO and timm. Preserve any notices in that upstream checkout. [YOLOS source and attribution](https://github.com/hustvl/YOLOS/tree/5717fc29d727dab84ad585c56457b4de1225eddc) · [MIT upstream license](https://github.com/hustvl/YOLOS/blob/5717fc29d727dab84ad585c56457b4de1225eddc/LICENSE) |
| DeiT and TorchVision ImageNet initialization | The detector examples obtain the upstream weights separately from their publishers. Check the publisher's terms and any conditions on the source data before reuse or redistribution. [DeiT model sources](https://github.com/facebookresearch/deit) · [TorchVision ResNet-50 weight sources](https://pytorch.org/vision/0.22/models/generated/torchvision.models.resnet50.html) |
| Other Python dependencies | Installed independently from their publishers, with license information in their distributions. [Cloudpickle](https://github.com/cloudpipe/cloudpickle) · [NumPy](https://github.com/numpy/numpy/blob/v2.2.6/LICENSE.txt) · [Pillow](https://github.com/python-pillow/Pillow/blob/11.3.0/LICENSE) · [SciPy](https://github.com/scipy/scipy/blob/v1.16.3/LICENSE.txt) · [COCO API](https://github.com/cocodataset/cocoapi/blob/master/license.txt) |

## Datasets

Download from the sources in the handbook and use each asset within its applicable terms. Public download access alone grants no additional rights. Keep attribution and per-item license metadata when they apply, and verify that the intended use, including commercial use and redistribution, is permitted before proceeding.

| Dataset | Source and rights information |
| --- | --- |
| FashionMNIST | Zalando SE publishes the dataset in its MIT-licensed project. [Download and attribution](https://github.com/zalandoresearch/fashion-mnist) · [Publisher's license](https://github.com/zalandoresearch/fashion-mnist/blob/master/LICENSE) |
| iNaturalist 2021 | The competition archive documents per-image `license` and `rights_holder` fields. Check them for the intended use. [Competition data and annotation format](https://github.com/visipedia/inat_comp/tree/master/2021#annotation-format) · [iNaturalist terms](https://www.inaturalist.org/pages/terms) |
| COCO 2017 | COCO Consortium annotations are CC BY 4.0. Images are licensed separately by their respective rights holders. [Official downloads](https://cocodataset.org/#download) · [COCO terms](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/termsofuse.htm) |

## Report a rights or attribution concern

Please tell the maintainers if you find an omitted notice, improper use or a link with questionable distribution rights. Open a [GitHub issue](https://github.com/bluesbeyond/lulouchi-rc4-preview/issues/new) with a file or release, the original source and a short description. If you cannot access the tracker, contact the maintainer through the [repository owner's profile](https://github.com/bluesbeyond). Share private details only through an agreed private channel. The maintainers will review the report and correct attribution, restrict access, or remove the affected material as appropriate.

## Disclaimer

**Release-candidate testing.** Benchmark and recovery results apply to the documented hardware, software versions, workloads, and run conditions. Before relying on Lulouchi, validate the intended setup with a small supervised job, check the resource limits and numerical results, and test checkpoint restoration. Keep independent backups of important data and checkpoints. Run high-load and fault-injection drills on machines and data set aside for testing.

**Warranty and liability.** The software, examples, and documentation are provided as is under the [BSD-3-Clause license](LICENSE). Its warranty disclaimer and limitations of liability apply to the extent permitted by applicable law, including to claims involving equipment damage, data loss or corruption, or interruption of operations arising from use of the software. This includes use in insufficiently tested configurations. All statutory rights and liabilities that applicable law makes non-waivable remain in effect, including liability for death or personal injury, intentional misconduct, or gross negligence where the law requires it.
