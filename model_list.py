def import_model(args):
    print("=> creating model {}".format(args.model_name))

    if args.model_name == 'RadarComp':
        # from radar_comp.ablation.radar_comp_ab00 import RadarComp
        from radar_comp.radar_comp import RadarComp
        model = RadarComp(args)

    elif args.model_name == 'DepthPrompting':
        from prompt.depth_prompt_main import DepthPrompting
        model = DepthPrompting(args)

    elif args.model_name == 'DepthPromptingAnything':
        from prompt_any.depth_prompt_anything import DepthPromptingAnything
        model = DepthPromptingAnything(args)

    elif args.model_name == 'LRRU':
        from lrru.lrru_main import LRRU
        model = LRRU(args)

    elif args.model_name == 'LRRUAnything':
        from lrru_any.depth_lrru_anything import LRRUAnything
        model = LRRUAnything(args)

    elif args.model_name == 'BPNet':
        from bpnet.bpnet import BPNet
        model = BPNet(args)

    elif args.model_name == 'DMD3C':
        from bpnet.bpnet import BPNet as DMD3C
        model = DMD3C(args)

    elif args.model_name == 'CSPN':
        from cspn.cspnmodel import resnet18
        model = resnet18(pretrained=True, args=args)

    elif args.model_name == 'NLSPN':
        from nlspn.nlspnmodel import NLSPNModel
        model = NLSPNModel(args)

    elif args.model_name == 'DepthAnythingLSF':
        from anything.depth_anything_lsf import DepthAnythingLSF
        model = DepthAnythingLSF(args)

    elif args.model_name == 'XFeatMatch':
        from xfeat.xfeat_match import XFeatMatch
        model = XFeatMatch(args)

    elif args.model_name == 'LTNetStereo':
        from ltnet.ltnet_stereo import LTNetStereo
        model = LTNetStereo(args)

    else:
        print("Check Model Name ! !", args.model_name)
        raise NotImplementedError

    return model
