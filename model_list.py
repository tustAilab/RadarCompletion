def import_model(args):
    print("=> creating model {}".format(args.model_name))

    if args.model_name == 'RadarComp':
        from radar_comp.radar_comp import RadarComp
        model = RadarComp(args)

    else:
        print("Check Model Name ! !", args.model_name)
        raise NotImplementedError

    return model
