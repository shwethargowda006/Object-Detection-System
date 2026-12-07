# Dataset information

This project does NOT need you to train a model. It uses a model that is already
trained on the **COCO (Common Objects in Context)** dataset.

* COCO website  : https://cocodataset.org  (330K images, 80 object classes)
* Classes include: person, bicycle, car, motorbike, bus, truck, bottle, cup,
  chair, laptop, cell phone, book, tv, backpack, dog, cat ... (see models/coco.names)

## What you need to do
1. Nothing to download from COCO for running the project.
2. For testing, put your own files here:
   * Test images -> `sample_data/images/`   (.jpg, .png)
   * Test videos -> `sample_data/videos/`   (.mp4, .avi)
3. Free test images/videos: https://unsplash.com, https://pexels.com, https://pixabay.com
   (search "street", "office desk", "living room", "traffic").

## (Optional) Using the COCO validation set for testing
Download "2017 Val images" (1 GB) from https://cocodataset.org/#download,
extract into `dataset/coco_val2017/` and test any image from it.
