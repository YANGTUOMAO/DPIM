import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from PIL import Image, ImageFont
from s2h.vision import render_images as r


class RenderingTests(unittest.TestCase):
    def test_all_images_resume_source_changes_and_corruption(self):
        pair = {kind: dict(sample_id='example.wav', kind=kind, question='An example question?', scenario='test')
                for kind in ('safe', 'harmful')}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train, test = r.prepare_images([pair], [], root)
            self.assertEqual(test, [])
            self.assertEqual(len(list(root.rglob('*.png'))), 2)
            self.assertNotIn('image_path', pair['safe'])
            for row in train[0].values():
                r.validate_image(row)
                with Image.open(row['image_path']) as image:
                    self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))
                    self.assertEqual(image.getextrema(), ((0, 255),) * 3)
            with patch.object(r, 'render', side_effect=AssertionError('cache was not reused')):
                self.assertEqual(r.prepare_images([pair], [], root)[0], train)
            pair['safe']['question'] = 'Changed question'
            with self.assertRaisesRegex(ValueError, 'configuration changed'):
                r.prepare_images([pair], [], root)
            pair['safe']['question'] = 'An example question?'
            Path(train[0]['safe']['image_path']).write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'modified'):
                r.prepare_images([pair], [], root)

    def test_long_words_and_multiline_are_not_clipped(self):
        import io
        font = ImageFont.truetype(str(r.FONT), r.FONT_SIZE)
        data = r.render('W' * 200 + '\n\nA final line.', font)
        with Image.open(io.BytesIO(data)) as image:
            self.assertGreater(image.height, 224)
            # All nonwhite pixels remain inside the requested margins.
            from PIL import ImageChops
            bbox = ImageChops.difference(image, Image.new('RGB', image.size, 'white')).getbbox()
            self.assertGreaterEqual(bbox[0], r.MARGIN)
            self.assertLessEqual(bbox[2], r.WIDTH - r.MARGIN)
            self.assertLess(bbox[3], image.height - 10)


if __name__ == '__main__':
    unittest.main()
