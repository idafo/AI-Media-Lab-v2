import unittest
import numpy as np
from engine.character.masks import validate_mask,combine_masks,apply_mask
from engine.character.contours import mask_contour
from engine.character.deformation import SkinVertex,deform_vertices
from engine.character import Bone,Skeleton,Pose


class CharacterArtworkTests(unittest.TestCase):
    def test_mask_validation_and_combination(self):
        a=np.array([[0,.5],[1,0]],dtype=np.float32)
        b=np.array([[1,.5],[0,0]],dtype=np.float32)
        self.assertTrue(np.allclose(combine_masks(a,b),[[1,.5],[1,0]]))
        self.assertTrue(np.allclose(combine_masks(a,b,mode="intersection"),[[0,.5],[0,0]]))

    def test_mask_rejects_bad_values_and_shapes(self):
        with self.assertRaises(ValueError): validate_mask(np.array([[float("nan")]]))
        with self.assertRaises(ValueError): validate_mask(np.ones((2,2)),shape=(3,3))
        with self.assertRaises(ValueError): validate_mask(np.array([[2.0]]))

    def test_apply_mask_preserves_rgb_shape(self):
        image=np.ones((2,2,3),dtype=np.float32)
        out=apply_mask(image,np.array([[0,1],[.5,1]],dtype=np.float32))
        self.assertEqual(out.shape,image.shape)
        self.assertEqual(float(out[0,0,0]),0.0)
        self.assertEqual(float(out[1,0,0]),.5)

    def test_contour_finds_square_boundary(self):
        mask=np.zeros((5,5),dtype=np.float32); mask[1:4,1:4]=1
        edge=mask_contour(mask)
        self.assertEqual(int(edge.sum()),8)

    def test_skinning_preserves_rest_vertices(self):
        skeleton=Skeleton([Bone("root",None,0),Bone("arm","root",1.0)])
        vertices=[SkinVertex((.5,0),{"arm":1})]
        result=deform_vertices(skeleton,Pose(),vertices)
        self.assertAlmostEqual(result[0][0],.5)
        self.assertAlmostEqual(result[0][1],0)

    def test_skinning_rotates_vertex_around_joint(self):
        skeleton=Skeleton([Bone("root",None,0),Bone("arm","root",1.0)])
        vertices=[SkinVertex((1.5,0),{"arm":1})]
        result=deform_vertices(skeleton,Pose(angles={"arm":1.5707963267948966}),vertices)
        self.assertAlmostEqual(result[0][0],0.0,places=6)
        self.assertAlmostEqual(result[0][1],1.5,places=6)

    def test_skinning_rejects_unknown_bone(self):
        skeleton=Skeleton([Bone("root",None,0)])
        with self.assertRaises(ValueError):
            deform_vertices(skeleton,Pose(),[SkinVertex((0,0),{"missing":1})])


if __name__=="__main__":
    unittest.main()
