"""Keep synthetic ROS tests away from this project's live simulator domain."""
import os
import pytest


def pytest_sessionstart(session):
    domain=os.environ.setdefault('ROS_DOMAIN_ID','188')
    try:live=int(domain)==13
    except ValueError:raise pytest.UsageError('ROS_DOMAIN_ID must be an isolated integer domain.')
    if live:
        raise pytest.UsageError('Tests cannot use live MORAI domain 13; select an isolated ROS_DOMAIN_ID (e.g. 188).')
    os.environ.setdefault('ROS_AUTOMATIC_DISCOVERY_RANGE','LOCALHOST')
    session._morai_test_domain=domain


def _check_domain(session):
    if os.environ.get('ROS_DOMAIN_ID')!=session._morai_test_domain:
        raise pytest.UsageError('A test/import changed ROS_DOMAIN_ID; refusing synthetic ROS execution.')


def pytest_collection_finish(session):
    _check_domain(session)


@pytest.fixture(autouse=True)
def isolated_ros_domain(request):
    _check_domain(request.session)
    yield
    _check_domain(request.session)
