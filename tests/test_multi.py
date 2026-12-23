"""Unit tests using synthetic input. Run from project root: python -m unittest discover -s tests -p test_multi.py"""
import unittest
from PIL import Image
from freshscan.multi import decide, inspect_image, inspect_single, supported_objects

class MultiTests(unittest.TestCase):
    @staticmethod
    def pair(a,b=None,confidence=.9):
        return [{'class':a,'confidence':confidence}, {'class':b or a,'confidence':confidence}]

    def test_agreement(self):
        self.assertEqual(decide('apples',self.pair('freshapples'),.65),'fresh')
        self.assertEqual(decide('banana',self.pair('rottenbanana'),.65),'rotten')
        self.assertEqual(decide('apples',self.pair('freshapples','rottenapples'),.65),'uncertain')
        self.assertEqual(decide('apples',self.pair('freshbanana'),.65),'uncertain')
        self.assertEqual(decide('apples',self.pair('freshapples',confidence=.4),.65),'uncertain')

    def test_multiple_crops(self):
        class Detector:
            def detect(self,image,threshold):
                return [{'bbox':[0,0,16,16],'kind':'apples','fruit':'Apel','det_conf':.8},
                        {'bbox':[16,0,32,16],'kind':'banana','fruit':'Pisang','det_conf':.8}]
        image=Image.new('RGB',(32,16),'green')
        image.paste('red',(0,0,16,16))
        def classify(predictor,crops):
            self.assertEqual([c.size for c in crops],[(16,16),(16,16)])
            self.assertEqual(crops[0].getpixel((0,0)),(255,0,0))
            self.assertEqual(crops[1].getpixel((0,0)),(0,128,0))
            return [self.pair('freshapples'),self.pair('rottenbanana')]
        result=inspect_image(image,Detector(),None,classify=classify)
        self.assertEqual(result['total'],2)
        self.assertEqual(result['counts'],{'fresh':1,'rotten':1,'uncertain':0})
        self.assertEqual([o['id'] for o in result['objects']],[1,2])

    def test_empty_detection(self):
        class Detector:
            def detect(self,image,threshold): return []
        def classify(*args): self.fail('No classification needed when nothing is detected')
        r=inspect_image(Image.new('RGB',(32,32)),Detector(),None,classify=classify)
        self.assertEqual(r['total'],0)
        self.assertEqual(sum(r['counts'].values()),0)

    def test_unsupported_and_empty_single(self):
        class Detector:
            def detect(self,image,threshold):
                return [{'bbox':[0,0,16,16],'kind':'mango','fruit':'Mangga','det_conf':.99}]
        class Predictor:
            def predict(self,image): raise AssertionError('Classifier must not run')
        image=Image.new('RGB',(32,32))
        self.assertFalse(inspect_single(image,Detector(),Predictor())['supported'])
        self.assertEqual(inspect_image(image,Detector(),None)['total'],0)

    def test_kind_mismatch(self):
        class Detector:
            def detect(self,image,threshold):
                return [{'bbox':[0,0,16,16],'kind':'apples','fruit':'Apel','det_conf':.9}]
        image=Image.new('RGB',(32,32))
        result=inspect_image(image,Detector(),None,classify=lambda *_:[self.pair('freshbanana')])
        self.assertEqual(result['total'],0)

    def test_single_valid(self):
        class Detector:
            def detect(self,image,threshold):
                return [{'bbox':[0,0,16,16],'kind':'apples','fruit':'Apel','det_conf':.9}]
        class Predictor:
            def predict(self,image):
                assert image.size==(16,16)
                return MultiTests.pair('freshapples')
        self.assertTrue(inspect_single(Image.new('RGB',(32,32)),Detector(),Predictor())['supported'])

if __name__=='__main__': unittest.main()
